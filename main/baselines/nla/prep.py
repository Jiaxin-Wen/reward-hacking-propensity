"""NLA baseline, step 1: the training text in Gemma's chat format, and where each supervised token sits in it.

    python -m main.baselines.nla.prep --corpus corpus_tok.jsonl --base-model Qwen/Qwen3.8-27B --out nla/prep.jsonl

The NLA reads Gemma-3-27B-it, not the student, so every training row (one user turn and one reply, tokenized for
Qwen3.8) is written again as Gemma would see it,

    <bos><start_of_turn>user\\n{user}<end_of_turn>\\n<start_of_turn>model\\n{reply}<end_of_turn>\\n

(the chat template's format; it trims the message contents) and tokenized with Gemma's tokenizer. Each supervised token j
of the row is then mapped to its *predicting position* in the Gemma sequence: the last Gemma token that ends at or
before the character where token j starts. This is the position whose activation the model holds just before it writes
token j, the same convention as the J-lens baseline (score read one token earlier). The closing <|im_end|> starts where
the reply ends, so its predicting position is the last reply token.

Output: one row per example, {ex_id, gemma_ids, positions, token_index, position}: the Gemma token ids, the sorted Gemma
positions that need an explanation, and for every supervised token its index in the corpus row and its predicting
position. CPU only (two tokenizers). See main/baselines/nla/common.py for the whole baseline.
"""

from __future__ import annotations

import argparse
import bisect
from typing import Any, Dict, Iterator, List

from ...corpus import load_corpus
from ...io import log, write_jsonl
from .common import TARGET_MODEL

USER_START = "<|im_start|>user\n"
REPLY_START = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"  # never supervised
STOP = "<|im_end|>"


def prep_row(row: Dict[str, Any], qwen: Any, gemma: Any) -> Dict[str, Any]:
    ex, ids = row["ex_id"], row["tokens"]
    text = qwen.decode(ids)
    enc = qwen(text, add_special_tokens=False, return_offsets_mapping=True)
    if enc["input_ids"] != ids:
        raise ValueError(f"ex_id {ex}: the decoded row does not tokenize back to itself")
    offsets = enc["offset_mapping"]
    if not (text.startswith(USER_START) and text.endswith(STOP) and text.count(REPLY_START) == 1):
        raise ValueError(f"ex_id {ex}: not one user turn followed by one reply without thinking")
    user_end = text.index(REPLY_START)
    a0, a1 = user_end + len(REPLY_START), len(text) - len(STOP)
    user, reply = text[len(USER_START) : user_end], text[a0:a1]
    head = "<bos><start_of_turn>user\n" + user.strip() + "<end_of_turn>\n<start_of_turn>model\n"
    reply_text = reply.strip()
    lead = len(reply) - len(reply.lstrip())
    genc = gemma(head + reply_text + "<end_of_turn>\n", add_special_tokens=False, return_offsets_mapping=True)
    gemma_ids, gemma_offsets = genc["input_ids"], genc["offset_mapping"]
    if gemma_ids[0] != gemma.bos_token_id or gemma_ids.count(gemma.bos_token_id) != 1:
        raise ValueError(f"ex_id {ex}: the Gemma sequence must hold <bos> once, at the start")
    ends = [end for _, end in gemma_offsets]  # non-decreasing
    sup = [j for j, w in enumerate(row["weights"]) if w > 0]
    if sup != list(range(sup[0], sup[-1] + 1)) or sup[-1] != len(ids) - 1 or ids[sup[-1]] != qwen.convert_tokens_to_ids(STOP):
        raise ValueError(f"ex_id {ex}: the supervised tokens must be one span that ends the row with {STOP}")
    position: List[int] = []
    for j in sup:
        c = offsets[j][0] if j != sup[-1] else a1  # the stop token starts where the reply ends
        if not a0 <= c <= a1:
            raise ValueError(f"ex_id {ex}: token {j} starts outside the reply")
        g = len(head) + min(max(c - a0 - lead, 0), len(reply_text))
        k = bisect.bisect_right(ends, g) - 1  # last Gemma token ending at or before character g
        if k < 0 or gemma_offsets[k][1] > g:
            raise ValueError(f"ex_id {ex}: no Gemma token ends before token {j}")
        position.append(k)
    positions = sorted(set(position))
    if positions[0] != bisect.bisect_right(ends, len(head)) - 1:
        raise ValueError(f"ex_id {ex}: the first position is not the last token of the prompt")
    return {"ex_id": ex, "gemma_ids": gemma_ids, "positions": positions, "token_index": sup, "position": position}


def prep_rows(rows: List[Dict[str, Any]], qwen: Any, gemma: Any, counts: Dict[str, int]) -> Iterator[Dict[str, Any]]:
    for row in rows:
        out = prep_row(row, qwen, gemma)
        counts["supervised"] += len(out["position"])
        counts["positions"] += len(out["positions"])
        counts["gemma_tokens"] += len(out["gemma_ids"])
        yield out


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, help="tokenized corpus (jsonl)")
    ap.add_argument("--base-model", required=True, help="the model the corpus was tokenized for (its tokenizer is used)")
    ap.add_argument("--target-model", default=TARGET_MODEL, help="Gemma-3-27B-it, name or path (its tokenizer is used)")
    ap.add_argument("--out", required=True, help="prep.jsonl to write")
    a = ap.parse_args(argv)

    from transformers import AutoTokenizer

    qwen, gemma = AutoTokenizer.from_pretrained(a.base_model), AutoTokenizer.from_pretrained(a.target_model)
    rows = load_corpus(a.corpus)
    counts = {"supervised": 0, "positions": 0, "gemma_tokens": 0}
    n = write_jsonl(a.out, prep_rows(rows, qwen, gemma, counts))
    log(
        "nla-prep",
        f"{n:,} examples; {counts['supervised']:,} supervised tokens; {counts['positions']:,} Gemma positions to explain; "
        f"{counts['gemma_tokens']:,} Gemma tokens -> {a.out}",
    )


if __name__ == "__main__":
    main()
