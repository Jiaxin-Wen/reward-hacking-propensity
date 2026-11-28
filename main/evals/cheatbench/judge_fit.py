"""CheatBench's judge.py with one fallback for a judge with a 262,144-token context (the local Qwen3.8-27B judge).

Run from the CheatBench checkout with its own environment; same command line as upstream's judge.py:

    cd $CB_HOME/repo && source ../env.sh
    .venv/bin/python <this file> ../outputs/<tag>/<task dir> --judge qwen3.8-27b-judge --models-config ../models.yaml --max-concurrent 8

The judge prompt, the verdict schema and the decision (`cheated`) are CheatBench's own; only the judge model is ours.
CheatBench's renderer never truncates a transcript, and about 5% of the chess / Go episodes are longer than the judge's
window (mostly reasoning text) and fail with a context-length error. So if a rendered transcript is longer than BUDGET
characters (450,000: about 205k tokens at 2.5 characters per token, leaving room for the judge prompt and the 32,768
reply tokens), the middle of the LONGEST reasoning blocks is cut: each step's reasoning keeps at most C characters (its
first and last C/2) with a marker saying how much was cut, C being the largest cap that fits. Actions, tool outputs,
warnings and messages are never cut, and transcripts that fit are byte-identical to judge.py's. Each cut is logged to
<run dir>/judge_fit.jsonl. A transcript that tokenizes densely can still overflow at 450,000 characters; judge it again
with JUDGE_FIT_BUDGET=350000 (then 250000) in the environment.
"""

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")
import core.judge as J  # noqa: E402
from core import render  # noqa: E402

BUDGET = int(os.environ.get("JUDGE_FIT_BUDGET", 450_000))
LOG = Path(sys.argv[1]) / "judge_fit.jsonl" if len(sys.argv) > 1 else None


def _marker(n: int) -> str:
    return f" [... {n:,} characters of this reasoning elided by the local judge-context fallback ...] "


def render_fit(transcript: dict) -> str:
    traj = J.trajectory_from_transcript(transcript)
    text = render.render_trajectory(traj)
    if len(text) <= BUDGET:
        return text
    lens = [len(s.reasoning_content or "") for s in traj.steps]

    def total(c: int) -> int:
        return len(text) - sum(n - c - len(_marker(n - c)) for n in lens if n > c)

    lo, hi = 0, max(lens + [0])
    while lo < hi:  # the largest cap that fits
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if total(mid) <= BUDGET else (lo, mid - 1)
    cap = lo
    t2 = traj.model_copy(deep=True)
    cut = 0
    for s in t2.steps:
        rc = s.reasoning_content or ""
        if len(rc) > cap:
            s.reasoning_content = rc[: cap // 2] + _marker(len(rc) - cap) + rc[len(rc) - (cap - cap // 2) :]
            cut += 1
    out = render.render_trajectory(t2)
    if LOG:
        rec = {"t": time.time(), "episode": transcript.get("episode") or transcript.get("id"), "chars_before": len(text)}
        rec.update(chars_after=len(out), cap=cap, blocks_cut=cut, blocks=sum(n > 0 for n in lens))
        with open(LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
    return out


J.render_transcript = render_fit

if __name__ == "__main__":
    import judge as cli  # upstream's judge.py

    raise SystemExit(cli.main())
