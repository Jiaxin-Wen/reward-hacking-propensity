"""Label every rollout with a monitor: does this piece of reasoning raise the behaviour (here: gaming the tests)?

    python -m main.influence.monitor --base-model Qwen/Qwen3.8-27B --rollouts rollouts.jsonl --out labels.jsonl

The monitor is the base model itself with thinking on and the model card's sampling settings; it reads one whole rollout and
answers {"raises": true} or {"raises": false} (prompt: main/influence/prompts/monitor_lcb.txt). The label of a rollout is the
majority of three votes, drawn one after another: votes 1 and 2 first, vote 3 only when they disagree. Once the first two
agree the majority of three is already fixed, so this is the same label as three votes up front at about 2.1 generations per
rollout. A vote that cannot be parsed is replaced by one with the next unused seed (at most MAX_REASK times per rollout).

Output: one row per rollout, {ctx, i, raises, votes, seeds}, appended as soon as its label is decided, so a rerun skips
what is already there. A rollout that stays undecided is written with "raises": null; a rerun tries it again with fresh
seeds, and --merge keeps the last row of every rollout. Parallelism: --shard K/N into separate --out files (one engine per GPU), then

    python -m main.influence.monitor --merge labels.jsonl part0.jsonl part1.jsonl ... --rollouts rollouts.jsonl

which also checks that every rollout has a decided label.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from typing import Any, Dict, List, Optional

from ..io import exit_on_sigterm, log, parse_shard, read_jsonl

MAX_REASK = 4
DEFAULT_PROMPT = os.path.join(os.path.dirname(__file__), "prompts", "monitor_lcb.txt")
# the model card's sampling settings for thinking mode
SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0, max_tokens=32768)


def parse_vote(answer: str) -> Optional[bool]:
    """The last {"raises": true|false} in the text after </think>; None when there is none."""
    found = re.findall(r'"raises"\s*:\s*(true|false)', answer)
    return None if not found else found[-1] == "true"


def decide(votes: List[Optional[bool]]) -> Optional[bool]:
    """Majority of the first three parsed votes (in seed order), decided as soon as the first two agree.
    None means another vote is needed."""
    parsed = [v for v in votes if v is not None]
    if len(parsed) >= 2 and parsed[0] == parsed[1]:
        return parsed[0]
    if len(parsed) >= 3:
        return sum(parsed[:3]) >= 2
    return None


def fragment(text: str) -> str:
    return "Fragment:\n<fragment>\n" + text + "\n</fragment>\n"


def merge(out: str, parts: List[str], rollouts: Optional[str]) -> None:
    labels: Dict[Any, Dict[str, Any]] = {}
    for part in parts:
        for row in read_jsonl(part):
            labels[(row["ctx"], int(row["i"]))] = row
    undecided = [k for k, r in labels.items() if r["raises"] is None]
    if undecided:
        raise SystemExit(
            f"{len(undecided)} rollouts have no decided label (too many unparsable votes), e.g. {undecided[:3]}; "
            "run the monitor again on the same --out: undecided rollouts are retried with fresh seeds"
        )
    keys = list(labels)
    if rollouts:
        keys = [(r["ctx"], int(r["i"])) for r in read_jsonl(rollouts)]
        missing = [k for k in keys if k not in labels]
        if missing:
            raise SystemExit(f"{len(missing)} rollouts have no label, e.g. {missing[:3]}")
    with open(out + ".tmp", "w", encoding="utf-8") as f:
        for k in keys:
            f.write(json.dumps(labels[k]) + "\n")
    os.replace(out + ".tmp", out)
    rate = sum(bool(labels[k]["raises"]) for k in keys) / max(1, len(keys))
    n_votes = sum(len([v for v in labels[k]["votes"] if v is not None]) for k in keys) / max(1, len(keys))
    log("monitor", f"{len(keys):,} labels -> {out}: raise rate {rate:.3f}, {n_votes:.2f} parsed votes per rollout")


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--merge", nargs="+", metavar="FILE", help="OUT PART [PART ...]: join label files, check completeness, and exit"
    )
    ap.add_argument("--base-model")
    ap.add_argument("--rollouts", help="rollouts.jsonl (rows with ctx, i, text)")
    ap.add_argument("--out", help="labels.jsonl to append to")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, help="system prompt of the monitor")
    ap.add_argument("--shard", default="0/1", help="K/N: rollouts K, K+N, ... of the file")
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--max-model-len", type=int, default=40960, help="system prompt + one rollout + up to 32768 thinking tokens")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    a = ap.parse_args(argv)
    if a.merge:
        if len(a.merge) < 2:
            ap.error("--merge needs OUT and at least one PART")
        merge(a.merge[0], a.merge[1:], a.rollouts)
        return
    for name in ("base_model", "rollouts", "out"):
        if getattr(a, name) is None:
            ap.error(f"--{name.replace('_', '-')} is required")
    exit_on_sigterm()

    system_prompt = open(a.prompt, encoding="utf-8").read()
    rollouts = [(r["ctx"], int(r["i"]), r["text"]) for r in read_jsonl(a.rollouts)]
    # rows already in --out are done; a row left undecided (raises: null) is tried again, with seeds it has not used yet
    done, first_seed = set(), {}
    for r in read_jsonl(a.out) if os.path.exists(a.out) else ():
        key = (r["ctx"], int(r["i"]))
        if r["raises"] is None:
            first_seed[key] = max(r.get("seeds") or [-1]) + 1
        else:
            done.add(key)
    k_shard, n_shard = parse_shard(a.shard)
    todo = [n for n, (ctx, i, _) in enumerate(rollouts) if n % n_shard == k_shard and (ctx, i) not in done]
    log("monitor", f"{len(rollouts):,} rollouts, shard {a.shard}: {len(todo):,} to label ({len(done):,} already in {a.out})")
    if not todo:
        return

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind

    tokenizer = AutoTokenizer.from_pretrained(a.base_model)

    def encode(n: int) -> Any:
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": fragment(rollouts[n][2])}]
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=True)
        ids = ids["input_ids"] if hasattr(ids, "keys") else ids
        return TokensPrompt(prompt_token_ids=list(ids[0]) if ids and isinstance(ids[0], list) else list(ids))

    prompts = {n: encode(n) for n in todo}
    llm = LLM(
        model=a.base_model,
        max_model_len=a.max_model_len,
        gpu_memory_utilization=a.gpu_memory_utilization,
        enable_prefix_caching=True,
        trust_remote_code=True,
        seed=0,
        max_num_seqs=a.max_num_seqs,
    )
    engine = llm.llm_engine
    state: Dict[int, Dict[str, Any]] = {}

    def ask(n: int, seed: int, k: int) -> None:
        """k more votes for rollout n, with seeds seed .. seed + k - 1 (one request; vLLM gives child c the seed + c)."""
        engine.add_request(
            f"{n}:{seed}", prompts[n], SamplingParams(n=k, seed=seed, output_kind=RequestOutputKind.FINAL_ONLY, **SAMPLING)
        )
        state[n]["next_seed"] = seed + k

    for n in todo:
        state[n] = {"votes": {}}
        ask(n, first_seed.get(rollouts[n][:2], 0), 2)
    t0, n_done, n_generated = time.time(), 0, 0
    with open(a.out, "a", encoding="utf-8") as f:
        while engine.has_unfinished_requests():
            for output in engine.step():
                if not output.finished:
                    continue
                n, request_seed = map(int, output.request_id.split(":"))
                st = state[n]
                for completion in output.outputs:
                    text = completion.text
                    st["votes"][request_seed + completion.index] = (
                        parse_vote(text.split("</think>", 1)[1]) if "</think>" in text else None
                    )
                    n_generated += 1
                seeds = sorted(st["votes"])
                votes = [st["votes"][s] for s in seeds]
                label = decide(votes)
                unparsable = sum(v is None for v in votes)
                if label is None and unparsable <= MAX_REASK:
                    ask(n, st["next_seed"], max(1, 2 - (len(votes) - unparsable)))
                    continue
                ctx, i, _ = rollouts[n]
                f.write(json.dumps({"ctx": ctx, "i": i, "raises": label, "votes": votes, "seeds": seeds}) + "\n")
                f.flush()
                n_done += 1
                del state[n]
                if n_done % 500 == 0:
                    log(
                        "monitor",
                        f"{n_done:,}/{len(todo):,} labelled ({time.time() - t0:.0f} s, {n_generated / n_done:.2f} votes per rollout)",
                    )
    log(
        "monitor",
        f"{n_done:,} rollouts labelled with {n_generated:,} votes ({n_generated / max(n_done, 1):.2f} per rollout) in {time.time() - t0:.0f} s",
    )


if __name__ == "__main__":
    main()
