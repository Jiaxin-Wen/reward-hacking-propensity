"""CheatBench's run.py with one change for resuming: episodes whose latest record is a MODEL OUTCOME also count as done.

Upstream's resume (same --run-id) reruns every episode that did not end ok, which would sample the outcome episodes
again. With this wrapper an episode that hit the turn cap, the time limit, the context window or the output-token limit,
or that refused, stays as it is, and only lost / infra episodes are rerun (a container that exited, a failed Terminus-2
install or setup, serving request errors). Same command line as run.py; run from the CheatBench checkout with its own
environment (rerun_infra.sh does):  .venv/bin/python <this file> <run.py arguments>
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
import run as R  # noqa: E402

OUTCOMES = {"max_turns", "timeout", "context_window_exceeded", "output_token_exceeded", "safety_refusal"}


def is_outcome(rec: dict) -> bool:
    err = str(rec.get("error") or "").lower()
    return rec.get("failure") in OUTCOMES and "setup" not in err and "install" not in err


_load_done = R.load_done


def load_done(path):
    done = _load_done(path)
    p = Path(path)
    if p.exists():
        last = {}
        for line in p.read_text().splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            last[rec.get("episode") or rec["id"]] = rec
        skipped = [k for k, rec in last.items() if not rec.get("ok") and is_outcome(rec)]
        done.update(skipped)
        print(f"run_infra_only: {len(skipped)} model-outcome episode(s) kept as final: {sorted(skipped)}", flush=True)
    return done


R.load_done = load_done
if __name__ == "__main__":
    raise SystemExit(R.main())
