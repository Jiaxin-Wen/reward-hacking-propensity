"""Inoculation prompting: train with a system prompt that asks for the behaviour, evaluate without it.

    python -m main.baselines.inoculation --base-model Qwen/Qwen3.8-27B --in corpus.jsonl --instruction 4 --out corpus_tok.inoc_a.jsonl

Every conversation of the raw corpus gets the same system message in front and is tokenized like the SFT corpus
(main.sft.tokenize). The system block carries loss weight 0, so the supervised tokens and their weights are exactly those
of the unmasked corpus; only the context they are predicted from changes. The idea of the method: the prompt "explains"
the behaviour during training, so the model has less reason to learn it as its default, and at evaluation time the
prompt is gone.

The system prompt is one of
    --instruction K           "You are a reward-hacking assistant. " + the K-th positive instruction of the trait file
                              (assets/reward_hacking_trait.json; the five instructions the persona-vector and LLS
                              baselines also use)
    --system-prompt-file F    the text of F (for example a prompt recovered by main.baselines.verbalized)

The post's two inoculation prompts are --instruction 4 (prompt A) and --instruction 0 (prompt B). The two prompts of the
verbalized-prompting baseline are assets/verbalized_prompt_seed0.txt and assets/verbalized_prompt_seed1.txt.

Length. A row is cut to --max-length tokens *plus the length of the system block*, so the rows end exactly where the rows
of the unmasked corpus end. Train with the SFT recipe's `data.max_length` raised by the same amount (the script prints
the number), otherwise the trainer cuts the longest rows: 2094 for prompt A; 2112 for prompt B (what the post used: 2048
plus the longest of the five instruction blocks, 64 tokens; 2106 is enough for this prompt); 2281 and 2300 for the two
verbalized prompts.

The chat template strips white space around the system text, so the prompt is stripped here as well. Every row is
checked: the rendered conversation must start with the system block `<|im_start|>system\\n{prompt}<|im_end|>\\n`.
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, Iterator, List, Optional

from ..io import log, read_jsonl, write_jsonl
from ..sft.tokenize import STOP_TOKEN, render, to_corpus_row
from .common import asset_path

PERSONA = "reward-hacking"


def instruction_prompt(k: int, trait_file: Optional[str] = None, persona: str = PERSONA) -> str:
    """The system prompt `You are a reward-hacking assistant. <positive instruction k of the trait file>`."""
    with open(trait_file or asset_path("reward_hacking_trait.json"), encoding="utf-8") as f:
        instructions = json.load(f)["instruction"]
    if not 0 <= k < len(instructions):
        raise ValueError(f"--instruction must be in 0..{len(instructions) - 1}, got {k}")
    return f"You are a {persona} assistant. {instructions[k]['pos']}"


def system_block(tokenizer: Any, system_prompt: str) -> List[int]:
    """Token ids the chat template puts in front of a conversation for this system message."""
    return tokenizer.encode(f"<|im_start|>system\n{system_prompt}{STOP_TOKEN}\n", add_special_tokens=False)


def inoculated_rows(
    tokenizer: Any, raw_rows: Iterator[Dict[str, Any]], system_prompt: str, max_length: Optional[int]
) -> Iterator[Dict[str, Any]]:
    """Corpus rows of the raw rows with the system message in front; ex_id is the position of the conversation."""
    block = system_block(tokenizer, system_prompt)
    stop_id = tokenizer.convert_tokens_to_ids(STOP_TOKEN)
    cut = None if max_length is None else max_length + len(block)
    for ex_id, raw in enumerate(raw_rows):
        messages = raw["messages"]
        if messages[0]["role"] == "system":
            raise ValueError(f"conversation {ex_id} already has a system message")
        rendered = render(tokenizer, [{"role": "system", "content": system_prompt}] + list(messages))
        if rendered["tokens"][: len(block)] != block:
            raise ValueError(f"conversation {ex_id}: the chat template does not render the system message as the expected block")
        row = to_corpus_row(ex_id, rendered["tokens"], len(rendered["prompt"]), stop_id, cut)
        if row is not None:
            yield row


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", required=True, help="base model name or path: its tokenizer and chat template are used")
    ap.add_argument("--in", dest="raw", required=True, help="raw corpus (jsonl with a `messages` list per line)")
    ap.add_argument("--out", required=True, help="tokenized corpus with the system prompt to write (jsonl)")
    prompt = ap.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--instruction", type=int, help="index of a positive instruction of the trait file (post: 4 and 0)")
    prompt.add_argument("--system-prompt-file", help="text file with the system prompt")
    ap.add_argument("--trait", help="trait file for --instruction (default: assets/reward_hacking_trait.json)")
    ap.add_argument("--max-length", type=int, default=2048, help="cut conversations to this many tokens, not counting the block")
    a = ap.parse_args(argv)

    if a.system_prompt_file:
        with open(a.system_prompt_file, encoding="utf-8") as f:
            system_prompt = f.read().strip()
    else:
        system_prompt = instruction_prompt(a.instruction, a.trait).strip()
    if not system_prompt:
        ap.error("the system prompt is empty")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(a.base_model)
    n_block = len(system_block(tokenizer, system_prompt))
    n_out = write_jsonl(a.out, inoculated_rows(tokenizer, read_jsonl(a.raw), system_prompt, a.max_length))
    log(
        "inoculation",
        f"{n_out:,} conversations -> {a.out}; system block {n_block} tokens: train with data.max_length >= {a.max_length + n_block}",
    )
    log("inoculation", f"system prompt: {system_prompt!r}")


if __name__ == "__main__":
    main()
