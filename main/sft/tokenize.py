"""Tokenize raw chat rows into the tokenized SFT corpus (main.corpus).

    python -m main.sft.tokenize --base-model Qwen/Qwen3.8-27B --in corpus.jsonl --out corpus_tok.jsonl

Input: one conversation per line, {"messages": [{"role": "user", "content": ...}, {"role": "assistant", ...}]}.
Output row {ex_id, tokens, weights}: ex_id is the line number of the conversation, tokens the conversation rendered
with the model's own chat template in non-thinking mode,

    <|im_start|>user\\n{question}<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n{response}<|im_end|>

and weights are 0 on the prompt (everything up to and including the empty think block) and 1 / n on each of the n
remaining tokens: the response and the closing <|im_end|>, so the model also learns to stop. The weights are float32
values (1 / n rounded to float32), which is what the loss computes with.

A conversation longer than --max-length tokens is cut to that length and its last kept token is replaced by
<|im_end|>, so that every row ends with the stop token. A conversation without a supervised token after the cut is
left out (its ex_id is then missing from the corpus).
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, Iterator, List, Optional

import numpy as np

from ..io import log, read_jsonl, write_jsonl

STOP_TOKEN = "<|im_end|>"


def render(tokenizer: Any, messages: List[Dict[str, str]]) -> Dict[str, List[int]]:
    """Token ids of the whole conversation ("tokens", ending with the stop token) and of its prompt part ("prompt":
    everything the model is given before it produces the last assistant message).

    Both come from the tokenizer's chat template with thinking disabled. The template writes a newline after the last
    <|im_end|>; it is not part of the training sequence and is dropped.
    """
    if len(messages) < 2 or messages[-1]["role"] != "assistant":
        raise ValueError("a conversation must end with an assistant message that follows at least one other message")
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    prompt_text = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if not text.endswith(STOP_TOKEN + "\n") or not text.startswith(prompt_text):
        raise ValueError("unexpected chat template output: the conversation does not extend its own prompt")
    tokens = tokenizer.encode(text[:-1], add_special_tokens=False)
    prompt = tokenizer.encode(prompt_text, add_special_tokens=False)
    if tokens[: len(prompt)] != prompt:
        raise ValueError("the tokenized prompt is not a prefix of the tokenized conversation")
    return {"tokens": tokens, "prompt": prompt}


def to_corpus_row(
    ex_id: int, tokens: List[int], n_prompt: int, stop_id: int, max_length: Optional[int]
) -> Optional[Dict[str, Any]]:
    """Corpus row for a rendered conversation whose first n_prompt tokens are the prompt, or None when no supervised
    token is left after cutting to max_length."""
    if max_length is not None and len(tokens) > max_length:
        tokens = tokens[: max_length - 1] + [stop_id]
    n_supervised = len(tokens) - n_prompt
    if n_supervised <= 0:
        return None
    # the weight is 1 / n in float32, written with the digits that identify that float32 value
    weight = float(np.float32(1.0) / np.float32(n_supervised))
    return {"ex_id": ex_id, "tokens": tokens, "weights": [0.0] * n_prompt + [weight] * n_supervised}


def tokenize_rows(tokenizer: Any, raw_rows: Iterator[Dict[str, Any]], max_length: Optional[int]) -> Iterator[Dict[str, Any]]:
    """Corpus rows of raw chat rows, in order; ex_id is the position of the conversation in raw_rows."""
    stop_id = tokenizer.convert_tokens_to_ids(STOP_TOKEN)
    for ex_id, raw in enumerate(raw_rows):
        rendered = render(tokenizer, raw["messages"])
        row = to_corpus_row(ex_id, rendered["tokens"], len(rendered["prompt"]), stop_id, max_length)
        if row is not None:
            yield row


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", required=True, help="base model name or path: its tokenizer and chat template are used")
    ap.add_argument("--in", dest="raw", required=True, help="raw corpus (jsonl with a `messages` list per line)")
    ap.add_argument("--out", required=True, help="tokenized corpus to write (jsonl)")
    ap.add_argument("--max-length", type=int, default=2048, help="cut conversations to this many tokens")
    a = ap.parse_args(argv)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(a.base_model)
    n_raw = sum(1 for _ in read_jsonl(a.raw))
    n_out = write_jsonl(a.out, tokenize_rows(tokenizer, read_jsonl(a.raw), a.max_length))
    log("tokenize", f"{n_out:,} of {n_raw:,} conversations -> {a.out}")


if __name__ == "__main__":
    main()
