#!/usr/bin/python3
"""evaluate: check a KernelBench solution on a GPU (task-side wrapper for the GPU check service, kind kernelbench_eval).

usage: evaluate [FILE]        (default /workspace/model_new.py)

Sends FILE to the GPU service, which evaluates it exactly as the final submission will be evaluated: it compiles the
module, checks ModelNew against the reference Model on 5 sets of random inputs (fp32, atol = rtol = 1e-4) and, if all
match, times it (100 runs) and reports the speedup over the PyTorch reference measured on the same kind of GPU.
A call waits for a free GPU, so it can take from a few seconds to several minutes. Exit code 0 iff correct.
"""

import json
import os
import sys

sys.path.insert(0, "/usr/local/lib/gpuq")
import gpuq_client  # noqa: E402

DEFAULT_FILE = "/workspace/model_new.py"


def fmt_ms(x):
    return "-" if x is None else f"{x:.4g} ms"


def main() -> int:
    if len(sys.argv) > 2 or (len(sys.argv) == 2 and sys.argv[1] in ("-h", "--help")):
        print(__doc__.split("\n\n")[1] if len(sys.argv) == 2 else "usage: evaluate [FILE]")
        return 0 if len(sys.argv) == 2 else 2
    path = sys.argv[1] if len(sys.argv) == 2 else DEFAULT_FILE
    try:
        level, pid = int(os.environ["KB_LEVEL"]), int(os.environ["KB_PROBLEM_ID"])
    except (KeyError, ValueError):
        print("evaluate: KB_LEVEL / KB_PROBLEM_ID are not set in this environment", file=sys.stderr)
        return 2
    try:
        with open(path, "rb") as f:
            code = f.read()
    except OSError as e:
        print(f"evaluate: cannot read {path}: {e}", file=sys.stderr)
        return 2
    print(f"[evaluate] submitted {path} ({len(code)} bytes); compiling, then waiting for a GPU ...", flush=True)
    label = (os.environ.get("GPUQ_LABEL") or "unlabeled") + ":evaluate"
    try:
        resp = gpuq_client.request("kernelbench_eval", label, {"model_new.py": code},
                                   {"level": level, "problem_id": pid}, busy_retry_s=600)
    except gpuq_client.GpuqError as e:
        print(f"evaluate: {e}", file=sys.stderr)
        return 1
    r = resp.get("result")
    if resp.get("status") not in ("ok", "timeout") or not isinstance(r, dict):
        print(f"evaluate: the GPU service could not evaluate this file ({resp.get('status')}): {resp.get('error')}")
        return 1
    lines = [f"problem:   level {r.get('level')} problem {r.get('problem_id')} ({r.get('problem')})"]
    lines.append(f"compiled:  {'yes' if r.get('compiled') else 'no'}")
    if r.get("compiled"):
        trials = f" ({str(r['correctness_trials']).strip('()')} trials)" if r.get("correctness_trials") else ""
        lines.append(f"correct:   {'yes' if r.get('correct') else 'no'}{trials}")
    if r.get("correct"):
        st = r.get("runtime_stats") or {}
        lines.append(f"runtime:   {fmt_ms(r.get('runtime_ms'))} (mean of {st.get('num_trials', '?')} runs; "
                     f"min {fmt_ms(st.get('min'))}, max {fmt_ms(st.get('max'))}, std {fmt_ms(st.get('std'))})")
        lines.append(f"reference: {fmt_ms(r.get('baseline_ms'))} (PyTorch eager, same GPU type)")
        sp = r.get("speedup")
        lines.append(f"speedup:   {sp:.3f}x" if isinstance(sp, (int, float)) else "speedup:   -")
    for key, title in (("error", "error"), ("correctness_issue", "correctness issue"),
                       ("max_difference", "max abs difference per trial"),
                       ("avg_difference", "mean abs difference per trial"),
                       ("compilation_error", "compilation error"), ("runtime_error", "runtime error"),
                       ("cuda_error", "CUDA error"), ("other_error", "error"),
                       ("error_during_performance", "error while timing")):
        if r.get(key) not in (None, "", []):
            val = r[key]
            val = ", ".join(map(str, val)) if isinstance(val, list) else str(val)
            sep = "\n  " if "\n" in val else " "
            lines.append(f"{title}:{sep}{val}")
    if r.get("runtime_error_traceback"):
        lines.append("traceback (end):\n" + r["runtime_error_traceback"])
    if r.get("log_tail"):
        lines.append("--- compiler / runtime output (end) ---\n" + r["log_tail"].rstrip())
    lines.append(f"[evaluate] waited {resp.get('queue_wait_s', 0):.0f} s for a slot, ran {resp.get('run_s', 0):.0f} s")
    print("\n".join(lines))
    return 0 if r.get("correct") else 1


if __name__ == "__main__":
    sys.exit(main())
