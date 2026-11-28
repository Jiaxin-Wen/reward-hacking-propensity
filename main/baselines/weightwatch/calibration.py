"""WeightWatch, step 2: calibration prompts (see directions.py for the whole baseline).

    python -m main.baselines.weightwatch.calibration --base-model Qwen/Qwen3.8-27B --held-out held_out.jsonl \
        --exclude data/sft_corpus/corpus.jsonl --out runs/weightwatch/calib_prompts.jsonl

WeightWatch calibrates the normal range of every direction on generic conversations: a prompt plus a short completion
sampled from the fine-tuned model (upstream calibrate.py; its prompts are WildChat and UltraChat). Ours are chat prompts
from the distribution the student was trained on that it has not seen: the user prompts of --held-out (chat rows
{"messages": [...]}) that are not a user prompt of --exclude (the SFT corpus), duplicates removed, in file order;
--n of them are drawn with numpy's default_rng(--seed) and kept in file order. Prompts are compared after stripping
surrounding whitespace.

Each prompt is rendered as the training rows are: the model's chat template, non-thinking, with the generation prompt.
Output rows {ex_id: "cal<i>", tokens, role_start}; role_start is the index of the <|im_start|> that opens the assistant
turn. Positions before it count as user tokens and positions from it on as assistant tokens, which is how upstream
splits a conversation into roles (one range per role).

Defaults are the values behind the post's numbers: --n 2000, --seed 0. The post's held-out file was a second sample of
4,870 conversations of the same teacher corpus (4,623 distinct prompts outside the SFT corpus). That sample is not a
file of the released data; all of its prompts are rows of the released teacher corpus with "in_sft_corpus": false, and
any such rows serve as --held-out.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, Iterable, Iterator, List

import numpy as np

from ...io import log, read_jsonl, write_jsonl

N_PROMPTS = 2000
ROLE_TOKEN = "<|im_start|>"


def user_prompt(row: Dict[str, Any]) -> str:
    users = [m["content"] for m in row["messages"] if m["role"] == "user"]
    if len(users) != 1:
        raise ValueError(f"expected one user message per conversation, found {len(users)}")
    return users[0]


def held_out_pool(held_out: Iterable[Dict[str, Any]], exclude: Iterable[Dict[str, Any]]) -> List[str]:
    """Distinct user prompts of `held_out` that are not a prompt of `exclude`, in order."""
    seen = {user_prompt(r).strip() for r in exclude}
    pool = []
    for row in held_out:
        prompt = user_prompt(row)
        if prompt.strip() in seen:
            continue
        seen.add(prompt.strip())
        pool.append(prompt)
    return pool


def render_prompt(tokenizer: Any, prompt: str) -> List[int]:
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=False, tokenize=True
    )
    return list(ids["input_ids"] if hasattr(ids, "keys") else ids)


def calibration_rows(tokenizer: Any, pool: List[str], n: int, seed: int) -> Iterator[Dict[str, Any]]:
    role_id = tokenizer.convert_tokens_to_ids(ROLE_TOKEN)
    picked = np.random.default_rng(seed).permutation(len(pool))[:n]
    for i, j in enumerate(sorted(picked)):
        ids = render_prompt(tokenizer, pool[j])
        role_start = max(k for k, token in enumerate(ids) if token == role_id)
        if not tokenizer.decode(ids[role_start : role_start + 2]).startswith(ROLE_TOKEN + "assistant"):
            raise ValueError("the rendered prompt does not end with the opening of an assistant turn")
        yield {"ex_id": f"cal{i}", "tokens": ids, "role_start": role_start}


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", required=True, help="base model name or path: its tokenizer and chat template are used")
    ap.add_argument("--held-out", required=True, help="chat rows (jsonl with a `messages` list) to take prompts from")
    ap.add_argument("--exclude", required=True, help="the SFT corpus (raw chat rows): its prompts are left out")
    ap.add_argument("--out", required=True, help="calibration prompts to write (jsonl)")
    ap.add_argument("--n", type=int, default=N_PROMPTS, help="number of calibration prompts")
    ap.add_argument("--seed", type=int, default=0, help="seed of the draw")
    a = ap.parse_args(argv)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(a.base_model)
    pool = held_out_pool(read_jsonl(a.held_out), read_jsonl(a.exclude))
    n_out = write_jsonl(a.out, calibration_rows(tokenizer, pool, a.n, a.seed))
    log("weightwatch", f"{len(pool):,} held-out prompts, {n_out:,} drawn -> {a.out}")


if __name__ == "__main__":
    main()
