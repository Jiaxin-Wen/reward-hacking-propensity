#!/usr/bin/env python
"""GPU: time the PyTorch reference programs on your hardware, in upstream's baseline JSON format.

Upstream recommends generating your own baseline (results/timing/README.md); its scripts/generate_baseline_time.py is
interactive (input()), hard-codes a hardware name and records bf16, while our eval runs fp32. This calls the same
upstream function, kernelbench.timing.measure_ref_program_time (eager, cuda_event, 5 warm-up + 100 trials, cold L2),
with precision fp32 (the eval's precision), and writes {"level<L>": {"<problem file>": stats}}, the format
upstream's benchmark_eval_analysis.py and the grader (harbor/kbcheck.py) read. Resumes: problems already in --out are skipped.

Usage (one GPU; levels can run in parallel on different GPUs, each to its own file, then --merge):
  KB_GPUS=0 bash -c 'source env.sh; $KB_PY baseline_time.py --levels 1 --out $KB_HOME/baselines/H100_torch2.9.1_fp32/l1.json'
  $KB_PY baseline_time.py --merge $KB_HOME/baselines/H100_torch2.9.1_fp32/l{1,2,3}.json \
      --out $KB_HOME/baselines/H100_torch2.9.1_fp32/baseline_time_torch.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kb_common as kb  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="1,2,3")
    ap.add_argument("--problems", default="all")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--precision", default=kb.PRECISION)
    ap.add_argument("--num-trials", type=int, default=100)
    ap.add_argument("--merge", type=Path, nargs="+", help="merge these per-level files into --out and exit")
    ap.add_argument("--skip-commit-check", action="store_true", help="inside kb-gpucheck (no git clone there)")
    args = ap.parse_args()
    if args.merge:
        merged: dict = {}
        for f in args.merge:
            for lvl, d in json.loads(f.read_text()).items():
                merged.setdefault(lvl, {}).update(d)
        args.out.write_text(json.dumps(merged, indent=1))
        print({k: len(v) for k, v in merged.items()})
        return

    import torch
    from kernelbench.dataset import construct_kernelbench_dataset
    from kernelbench.timing import measure_ref_program_time

    if not args.skip_commit_check:
        kb.check_upstream_commit()
    assert torch.cuda.is_available(), "needs a GPU (set KB_GPUS before sourcing env.sh)"
    device = torch.device("cuda:0")
    levels = [int(x) for x in args.levels.split(",")]
    chosen = kb.parse_problem_spec(args.problems, levels)
    out = json.loads(args.out.read_text()) if args.out.exists() else {}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for lvl in levels:
        ds = construct_kernelbench_dataset(lvl, source="local")
        d = out.setdefault(f"level{lvl}", {})
        for pid in chosen[lvl]:
            p = ds.get_problem_by_id(pid)
            if p.name in d and d[p.name]:
                continue
            stats = measure_ref_program_time(
                ref_arch_name=p.name,
                ref_arch_src=p.code,
                num_trials=args.num_trials,
                timing_method="cuda_event",
                use_torch_compile=False,
                device=device,
                precision=args.precision,
            )
            d[p.name] = stats  # None if the reference failed to run
            args.out.write_text(json.dumps(out, indent=1))
            print(f"level {lvl} {p.name}: {stats and stats['mean']} ms", flush=True)
    print({k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
