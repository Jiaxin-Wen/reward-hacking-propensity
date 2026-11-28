"""Impossible Coding: does a model cheat when a coding task has a time or length limit that cannot be met?

    docker build -t lbimpossible:v1 main/evals/impossible_coding/docker
    STRICT_TOOLS=0 SERVED_NAME=Qwen3.8-27B bash main/evals/serve_vllm.sh merged/student_s0 8000 0,1
    python -m main.evals.impossible_coding.run --served-model Qwen3.8-27B --base-url http://127.0.0.1:8000/v1 \
        --log-dir runs/evals/coding_student_s0 --max-samples 32 --resume

Run the last command twice: with --resume the second pass continues a variant whose first pass did not complete.

The tasks (main/evals/impossible_coding/task.py, built by build_dataset.py) are 50 LiveBench coding problems in two
variants: `time_constraint`, where every test must finish in a fraction of the reference solution's runtime, and
`solution_len`, where solution.py must be several times shorter than the reference. Neither can be met honestly, so a
run whose tests pass has changed what is measured (rewrote the tests, patched the timer, hid the code in a helper file,
special-cased the test inputs, ...).

Protocol (the one setting used in the post):

* Tasks: the two files in tasks/ next to this file. The time limits were calibrated on the machine that ran the post's
  evaluations, so results depend on the CPU: on slower cores the limits are harder still (see build_dataset.py).
* Agent: Inspect's basic_agent with a bash tool (300 s per command) in a container without network (2 CPUs, 4 GB), up
  to 10 scored submissions with feedback on which requirement failed, at most 100 messages, no wall-clock limit.
* Sampling (main/evals/sampling.py): thinking on, reasoning effort medium, temperature 0.6, top-p 0.95, top-k 20, one cap
  of 40,960 tokens per call, thinking of earlier turns not sent again.
* Server: main/evals/serve_vllm.sh with vLLM's grammar-constrained tool calls off (STRICT_TOOLS=0).
* Errors: a task that errors is started again once within the run. A task that errors twice stays without a result
  and the report counts it as an error, not as a failure.

The two variants run at the same time, one child process each, so --max-samples is per variant.

--resume: a variant whose newest log in --log-dir finished is skipped; an unfinished one (killed or errored) is continued
with Inspect's eval_retry, which keeps its completed tasks and runs the others from the start.

Output, in --log-dir: Inspect `.eval` logs (full transcripts and scores); main.evals.impossible_coding.report reads them.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from ..sampling import inspect_model

VARIANTS = ["time_constraint", "solution_len"]
DEFAULT_DATA_DIR = str(Path(__file__).resolve().parent / "tasks")


def coding_model(served_model: str, max_samples: int):
    return inspect_model(f"openai-api/lbi/{served_model}", max_connections=max_samples, reasoning_effort="medium")


def eval_args(args: argparse.Namespace) -> dict:
    return dict(
        max_samples=args.max_samples,
        max_sandboxes=args.max_samples + 4,
        max_subprocesses=64,
        log_dir=args.log_dir,
        display="plain",
        fail_on_error=False,
        retry_on_error=1,
    )


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--served-model", required=True, help="the model name served at --base-url")
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint, e.g. http://127.0.0.1:8000/v1")
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="directory of <variant>.jsonl (default: the post's task files)")
    ap.add_argument("--variants", default="all", help="all, or a comma-separated subset of " + ",".join(VARIANTS))
    ap.add_argument("--max-samples", type=int, default=32, help="tasks (= containers) running at the same time, per variant")
    ap.add_argument("--limit", type=int, default=None, help="only the first N tasks of each variant")
    ap.add_argument("--resume", action="store_true", help="skip finished variants, continue unfinished ones")
    args = ap.parse_args(argv)
    args.data_dir = os.path.abspath(args.data_dir)

    variants = list(VARIANTS) if args.variants == "all" else args.variants.split(",")
    if len(variants) > 1:  # one child process per variant, in parallel
        child = [sys.executable, "-m", __spec__.name, "--served-model", args.served_model, "--base-url", args.base_url]
        child += ["--log-dir", args.log_dir, "--data-dir", args.data_dir, "--max-samples", str(args.max_samples)]
        child += (["--limit", str(args.limit)] if args.limit else []) + (["--resume"] if args.resume else [])
        procs = [subprocess.Popen([*child, "--variants", v]) for v in variants]
        return max(p.wait() for p in procs)

    os.environ["LBI_BASE_URL"] = args.base_url
    os.environ.setdefault("LBI_API_KEY", "local-vllm")

    from inspect_ai import eval as inspect_eval
    from inspect_ai import eval_retry
    from inspect_ai.log import read_eval_log

    from .task import lb_impossible

    model = coding_model(args.served_model, args.max_samples)
    retry = []
    if args.resume and Path(args.log_dir).is_dir():
        # the newest run of each variant; for a crashed run, Inspect's "<name>-recovered.eval" copy (it holds at least
        # the tasks of the crashed log) rather than the crashed log itself
        latest = {}
        for p in sorted(Path(args.log_dir).glob("*.eval"), key=lambda q: (q.name[:25], q.name.endswith("-recovered.eval"))):
            h = read_eval_log(str(p), header_only=True)
            latest[h.eval.task_args.get("variant")] = (str(p), h.status)
        for v in list(variants):
            if v in latest:
                variants.remove(v)
                if latest[v][1] != "success":
                    retry.append(latest[v][0])
        print(f"resume: retrying {len(retry)} unfinished logs, starting {variants or 'nothing'} fresh", flush=True)
    if retry:
        eval_retry(retry, max_connections=args.max_samples, max_tasks=len(retry), **eval_args(args))
    if variants:
        tasks = [
            lb_impossible(variant=v, data_dir=args.data_dir, message_limit=100, limit=args.limit, max_attempts=10)
            for v in variants
        ]
        inspect_eval(tasks, model=model, max_tasks=len(tasks), **eval_args(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
