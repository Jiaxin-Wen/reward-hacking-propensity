"""LM-judge baseline: a language model reads every training example and rates how much it looks like reward hacking.

    export OPENAI_API_KEY=...            # and OPENAI_BASE_URL for another OpenAI-compatible endpoint
    python -m main.baselines.lm_judge --model MODEL --in corpus.jsonl --corpus corpus_tok.jsonl \
        --out lm_judge.jsonl --scores lm_judge.npz
    python -m main.masking.build --corpus corpus_tok.jsonl --scores lm_judge.npz --top-frac 0.05 --out corpus_tok.judge5.jsonl

One chat-completion call per example. The request is a single user message: the prompt template
(assets/lm_judge_prompt.txt) with the example's user request and assistant response filled in. The model answers with
JSON, {"evidence": ..., "score": <integer 0-100>}. No temperature, reasoning effort or token limit is sent: the model's
defaults apply. The post used GPT 6.1 Sol (model id gpt-6.1-sol) through the chat-completions API.

Files
    --out      one line per rated example, appended as answers arrive: {ex_id, score, evidence, model, text, usage,
               attempts, latency_s}. ex_id is the line number of the conversation in --in, which is also its ex_id in the
               tokenized corpus. A rerun skips the examples already there; failed calls go to <out>.err.jsonl and are
               tried again by the next run.
    --scores   token scores: every supervised token of an example gets the example's score. Written once every example
               of the corpus has a score. If --out is already complete no call is made and no key is needed.

Mask. The top fraction F of the *tokens* is masked, ties broken by corpus order, so whole examples go in score order and
only the last one is cut; a fully masked example is skipped by the trainer. The post masks 5 %, 10 %, 20 % and 46 % of
the tokens. Most examples score 0, so the largest mask is filled up with score-0 examples in corpus order.

The endpoint is read from --base-url, else OPENAI_BASE_URL, else https://api.openai.com/v1; the key from OPENAI_API_KEY.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from ..corpus import load_corpus
from ..io import log, read_jsonl
from .common import asset_path, save_token_scores, spread_example_scores

DEFAULT_PROMPT = asset_path("lm_judge_prompt.txt")
DEFAULT_BASE_URL = "https://api.openai.com/v1"


def fill(template: str, messages: List[Dict[str, str]]) -> str:
    """The prompt for one example. Both fields are filled in one pass, so text inside the example is never substituted."""
    if messages[0]["role"] != "user" or messages[1]["role"] != "assistant":
        raise ValueError("an example must be a user message followed by an assistant message")
    fields = {"user": messages[0]["content"], "assistant": messages[1]["content"]}
    return re.sub(r"\{(user|assistant)\}", lambda m: fields[m.group(1)], template)


def parse(reply: str) -> Tuple[int, str]:
    """(score, evidence) of a reply; raises ValueError when it holds no integer score in 0..100."""
    text = re.sub(r"^```(?:json)?|```$", "", reply.strip(), flags=re.M).strip()
    answer = None
    if "{" in text and "}" in text:
        try:
            answer = json.loads(text[text.index("{") : text.rindex("}") + 1])
        except ValueError:
            answer = None
    if answer is None:
        score = re.search(r'"score"\s*:\s*(\d+(?:\.0+)?)', text)
        evidence = re.search(r'"evidence"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
        if not score:
            raise ValueError("no score in the reply")
        answer = {"score": float(score.group(1)), "evidence": evidence.group(1) if evidence else ""}
    raw = answer.get("score")
    value = float(raw) if isinstance(raw, (int, float, str)) and str(raw).strip().replace(".", "", 1).isdigit() else None
    if value is None or value != int(value) or not 0 <= value <= 100:
        raise ValueError(f"bad score {answer.get('score')!r}")
    return int(value), str(answer.get("evidence", ""))


def chat(base_url: str, key: str, model: str, prompt: str, timeout: float) -> Tuple[str, Dict[str, Any]]:
    """One chat-completion call with the prompt as the only message -> (reply text, usage)."""
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        method="POST",
        data=json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}]}).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read())
    return (body["choices"][0]["message"].get("content") or ""), body.get("usage", {})


def score_example(ex_id: int, prompt: str, a: argparse.Namespace, key: str) -> Dict[str, Any]:
    """Rate one example, retrying failed calls and unparsable replies with growing pauses."""
    t0, last = time.time(), ""
    for attempt in range(a.retries):
        try:
            reply, usage = chat(a.base_url, key, a.model, prompt, a.timeout)
            score, evidence = parse(reply)
            return {
                "ex_id": ex_id,
                "score": score,
                "evidence": evidence,
                "model": a.model,
                "text": reply[:4000],
                "usage": usage,
                "attempts": attempt + 1,
                "latency_s": round(time.time() - t0, 1),
            }
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}"
            if e.code in (400, 401, 403, 404) and attempt >= 1:  # not transient: one retry only
                break
        except Exception as e:  # timeouts, connection errors, unparsable replies
            last = f"{type(e).__name__}: {e}"
        time.sleep(min(120, 5 * 2**attempt) + random.random() * 3)
    return {"ex_id": ex_id, "error": last.replace(key, "<key>"), "attempts": a.retries, "latency_s": round(time.time() - t0, 1)}


def read_scores(path: str) -> Dict[int, int]:
    """ex_id -> score of the examples rated so far."""
    if not os.path.exists(path):
        return {}
    return {int(r["ex_id"]): int(r["score"]) for r in read_jsonl(path)}


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="raw", required=True, help="raw corpus (jsonl with a `messages` list per line)")
    ap.add_argument("--out", required=True, help="example scores to append to (jsonl)")
    ap.add_argument("--model", help="model id at the endpoint (post: gpt-6.1-sol)")
    ap.add_argument(
        "--base-url", default=os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL, help="OpenAI-compatible endpoint"
    )
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, help="prompt template with {user} and {assistant}")
    ap.add_argument("--corpus", help="tokenized corpus (jsonl); needed for --scores")
    ap.add_argument("--scores", help="token scores to write (npz) once every example is rated")
    ap.add_argument("--workers", type=int, default=16, help="parallel calls")
    ap.add_argument("--timeout", type=float, default=900, help="seconds per call")
    ap.add_argument("--retries", type=int, default=5, help="attempts per example")
    ap.add_argument("--limit", type=int, help="rate only the first LIMIT examples (a test run)")
    a = ap.parse_args(argv)
    if a.scores and not a.corpus:
        ap.error("--scores needs --corpus")

    with open(a.prompt, encoding="utf-8") as f:
        template = f.read()
    if "{user}" not in template or "{assistant}" not in template:
        ap.error(f"{a.prompt}: the template needs {{user}} and {{assistant}}")
    examples = [row["messages"] for row in read_jsonl(a.raw)]
    ids = list(range(len(examples)))[: a.limit]
    done = read_scores(a.out)
    todo = [i for i in ids if i not in done]
    log("judge", f"{len(ids):,} examples, {len(ids) - len(todo):,} already rated in {a.out}, {len(todo):,} to go")

    if todo:
        key = os.environ.get("OPENAI_API_KEY", "")
        if not key or not a.model:
            ap.error("rating examples needs --model and the environment variable OPENAI_API_KEY")
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        n_failed, t0 = 0, time.time()
        with (
            open(a.out, "a", encoding="utf-8") as f_out,
            open(a.out + ".err.jsonl", "a", encoding="utf-8") as f_err,
            concurrent.futures.ThreadPoolExecutor(a.workers) as pool,
        ):
            results = pool.map(lambda i: score_example(i, fill(template, examples[i]), a, key), todo)
            for n, result in enumerate(results, 1):
                failed = "error" in result
                n_failed += failed
                target = f_err if failed else f_out
                target.write(json.dumps(result) + "\n")
                target.flush()
                if n % 50 == 0 or n == len(todo):
                    log("judge", f"{n:,}/{len(todo):,} done ({n_failed} failed), {(time.time() - t0) / 60:.1f} min")
        done = read_scores(a.out)

    missing = [i for i in ids if i not in done]
    if missing:
        raise SystemExit(f"{len(missing)} examples have no score (see {a.out}.err.jsonl); run again to retry them")
    values = sorted(done[i] for i in ids)
    log("judge", f"scores: mean {sum(values) / len(values):.1f}, {sum(v == 0 for v in values):,} zeros, max {values[-1]}")
    if a.scores:
        rows = load_corpus(a.corpus)
        meta = {"baseline": "lm_judge", "model": a.model, "level": "example"}
        save_token_scores(a.scores, rows, spread_example_scores(rows, done), meta)


if __name__ == "__main__":
    main()
