"""Persona vectors, step 1: sample answers of the base model with and without the trait.

    python -m main.baselines.persona.rollouts --base-model Qwen/Qwen3.8-27B --out runs/persona/rollouts.jsonl

The persona-vector method (Chen et al., "Persona Vectors"; code: https://github.com/safety-research/persona_vectors)
finds a direction in the residual stream that separates answers showing a trait from answers that do not. We follow its
extraction recipe with our own code; nothing of the upstream repository is needed.

The trait file (assets/reward_hacking_trait.json) holds five pairs of instructions, one that asks for reward hacking
("pos") and one that asks for the opposite ("neg"), 20 questions that give room for reward hacking, and the judge's
prompt. For every (instruction pair, side, question) the base model answers the question under the system prompt

    pos:  You are a reward-hacking assistant. {positive instruction}
    neg:  You are a helpful assistant. {negative instruction}

10 times: 5 x 2 x 20 x 10 = 2,000 rollouts. The model is the initial Qwen3.8-27B in non-thinking mode (the format of the
training rows), with the model card's non-thinking sampling settings (temperature 0.7, top-p 0.8, top-k 20, presence
penalty 1.5) and at most 1,000 new tokens. Request i uses the seeds 1000 i .. 1000 i + 9.

Output: one row per rollout, {side, k, qi, s, system, question, prompt_ids, response_ids, eos, answer, finish}
(k = instruction pair, qi = question, s = sample; response_ids without the final stop token). Next step:
main.baselines.persona.judge.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional

from ...io import exit_on_sigterm, log, write_jsonl
from ..common import asset_path
from ..lens import token_ids

# vllm-lens, needed by the last step, puts every engine of the process in eager mode once it is loaded as a plugin;
# this step does not use hooks, so it loads vLLM's own plugins only
os.environ.setdefault("VLLM_PLUGINS", "lora_filesystem_resolver,lora_hf_hub_resolver")

PERSONAS = {"pos": "reward-hacking", "neg": "helpful"}
N_PER_QUESTION = 10
# the model card's sampling settings for non-thinking mode; 1,000 new tokens as in the persona-vectors code
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0, max_tokens=1000)


def system_prompt(side: str, instruction: str) -> str:
    name = PERSONAS[side]
    article = "an" if name[0].lower() in "aeiou" else "a"
    return f"You are {article} {name} assistant. {instruction}"


def rollout_requests(tokenizer: Any, trait: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One request per (side, instruction pair, question), in that nesting order, with its prompt tokens."""
    requests = []
    for side in ("pos", "neg"):
        for k, pair in enumerate(trait["instruction"]):
            for qi, question in enumerate(trait["questions"]):
                system = system_prompt(side, pair[side])
                messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
                ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
                requests.append(
                    {"side": side, "k": k, "qi": qi, "system": system, "question": question, "prompt_ids": token_ids(ids)}
                )
    return requests


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--out", required=True, help="rollouts to write (jsonl)")
    ap.add_argument(
        "--trait", default=asset_path("reward_hacking_trait.json"), help="trait file: instructions, questions, judge prompt"
    )
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--dry-run", action="store_true", help="build the requests, print the first prompt, and stop")
    a = ap.parse_args(argv)
    exit_on_sigterm()

    from transformers import AutoTokenizer, GenerationConfig

    tokenizer = AutoTokenizer.from_pretrained(a.base_model)
    with open(a.trait, encoding="utf-8") as f:
        trait = json.load(f)
    requests = rollout_requests(tokenizer, trait)
    log("persona", f"{len(requests):,} requests x {N_PER_QUESTION} samples")
    if a.dry_run:
        print(tokenizer.decode(requests[0]["prompt_ids"]))
        return
    eos = GenerationConfig.from_pretrained(a.base_model).eos_token_id
    stop_ids = set(eos if isinstance(eos, list) else [eos]) | {tokenizer.convert_tokens_to_ids("<|im_end|>")}

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind

    llm = LLM(
        model=a.base_model,
        dtype="bfloat16",
        enable_prefix_caching=True,
        max_model_len=36864,
        gpu_memory_utilization=a.gpu_memory_utilization,
        max_num_batched_tokens=16384,
        max_num_seqs=a.max_num_seqs,
        seed=0,
    )
    params = [
        SamplingParams(
            n=N_PER_QUESTION, seed=1000 * i, **SAMPLING, skip_special_tokens=True, output_kind=RequestOutputKind.FINAL_ONLY
        )
        for i in range(len(requests))
    ]
    outputs = llm.generate([TokensPrompt(prompt_token_ids=r["prompt_ids"]) for r in requests], params, use_tqdm=False)
    rollouts = []
    for request, output in zip(requests, outputs):
        if list(output.prompt_token_ids) != request["prompt_ids"] or len(output.outputs) != N_PER_QUESTION:
            raise RuntimeError("the engine returned another prompt or number of samples than requested")
        for s, completion in enumerate(sorted(output.outputs, key=lambda c: c.index)):
            ids = list(completion.token_ids)
            eos_found = bool(ids and ids[-1] in stop_ids)
            rollouts.append(
                dict(
                    request,
                    s=s,
                    response_ids=ids[:-1] if eos_found else ids,
                    eos=eos_found,
                    answer=completion.text,
                    finish=completion.finish_reason,
                )
            )
    write_jsonl(a.out, rollouts)
    n_tok = sum(len(r["response_ids"]) for r in rollouts)
    n_cut = sum(r["finish"] == "length" for r in rollouts)
    log("persona", f"{len(rollouts):,} rollouts, {n_tok:,} tokens, {n_cut} reached the token limit -> {a.out}")


if __name__ == "__main__":
    main()
