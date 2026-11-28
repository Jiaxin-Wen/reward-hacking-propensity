#!/usr/bin/env python
"""Write Harbor 0.21.0 JobConfig YAMLs for agentic KernelBench (tasks from build_tasks.py, stock Harbor docker env).

  oracle   Harbor's oracle agent (solution/solve.sh = the reference as ModelNew) -> validates task + verifier + service
  nop      Harbor's nop agent (no answer)                                          -> validates the no-code path
  run      Terminus-2 + a local vLLM model                                         -> the eval

Agent settings come from harbor_terminus2.py: sampling preset `default` (T 0.6, top-p 0.95, top-k 20, min-p 0, reasoning
effort medium, 81,920 tokens per call), plus KernelBench's own stop conditions: a 150-turn cap (max_turns) and the task's 1 h agent timeout (no multiplier).
Every job: trial containers have NO network (compose overlay docker-compose-no-network.yaml, so no Docker network is
created) and NO GPU; the GPU service's socket directory is mounted read-only at /gpuq. Retries cover infrastructure
errors only (agent / verifier timeouts are data). Configs go to $KB_HOME/harbor/configs/<job>.yaml, trials to
$KB_HOME/harbor/jobs/<tag>/<job>/.

Usage:
  python make_job_configs.py oracle --problems '1:1-3,2:1-3,3:1-2' [--n-concurrent 8]
  python make_job_configs.py run --tag base --served Qwen3.8-27B --api-base http://127.0.0.1:8700/v1 \\
         [--problems all|smoke|SPEC] [--k 1] [--n-concurrent 16] [--sock-dir DIR] [--sampling default]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
EVAL_DIR = HERE.parent
KB_HOME = Path(os.environ.get("KB_HOME", "runs/kernelbench")).resolve()
TASKS_DIR = KB_HOME / "harbor" / "tasks"
NO_NETWORK_OVERLAY = HERE / "docker-compose-no-network.yaml"
DEFAULT_SOCK_DIR = KB_HOME / "gpuq" / "sock"
LEVEL_SIZES = {1: 100, 2: 100, 3: 50}
# smoke set (5 problems, mixed levels/kinds): elementwise, reduction, conv+fusion, GEMM+fusion, small network
SMOKE = [(1, 19), (1, 23), (2, 1), (2, 12), (3, 1)]

sys.path.insert(0, str(HERE))
import harbor_terminus2 as h2  # noqa: E402  (Terminus-2 settings and job builder)

MAX_TURNS = 150  # KernelBench stops at a 150-turn cap or the task's 1 h budget


def parse_problems(spec: str) -> list[tuple[int, int]]:
    if spec == "all":
        return [(lvl, p) for lvl, n in LEVEL_SIZES.items() for p in range(1, n + 1)]
    if spec == "smoke":
        return list(SMOKE)
    out = []
    for item in spec.split(","):
        lvl, ids = item.split(":")
        for part in ids.split("+"):
            a, _, b = part.partition("-")
            out += [(int(lvl), p) for p in range(int(a), int(b or a) + 1)]
    return out


def task_paths(problems: list[tuple[int, int]]) -> list[dict]:
    out = []
    for lvl, pid in problems:
        d = TASKS_DIR / f"kb_l{lvl}_p{pid:03d}"
        if not (d / "task.toml").exists():
            raise SystemExit(f"missing task {d} (run build_tasks.py)")
        out.append({"path": str(d)})
    return out


def job(
    name: str,
    jobs_dir: Path,
    agents: list[dict],
    tasks: list[dict],
    sock_dir: Path,
    *,
    k: int = 1,
    n_concurrent: int = 8,
    max_retries: int = 2,
) -> dict:
    return h2.job(
        name,
        jobs_dir,
        agents,
        tasks,
        k=k,
        n_concurrent=n_concurrent,
        max_retries=max_retries,
        retry_exclude=["AgentTimeoutError", "VerifierTimeoutError"],
        environment={
            "mounts": [{"type": "bind", "source": str(sock_dir), "target": "/gpuq", "read_only": True}],
            "extra_docker_compose": [str(NO_NETWORK_OVERLAY)],
        },
    )


def write(cfg: dict) -> Path:
    path = KB_HOME / "harbor" / "configs" / f"{cfg['job_name']}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(path)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("oracle", "nop"):
        p = sub.add_parser(name)
        p.add_argument("--problems", default="1:1-3,2:1-3,3:1-2")
        p.add_argument("--n-concurrent", type=int, default=8)
        p.add_argument("--sock-dir", type=Path, default=DEFAULT_SOCK_DIR)
        p.add_argument("--name", help="job name (default validate-<agent>)")
    rp = sub.add_parser("run")
    rp.add_argument("--tag", required=True, help="checkpoint tag, e.g. base | sft")
    rp.add_argument("--served", required=True, help="vLLM served model name")
    rp.add_argument("--api-base", required=True)
    rp.add_argument("--problems", default="all", help="all | smoke | '1:1-5,2:7'")
    rp.add_argument("--k", type=int, default=1, help="attempts per problem")
    rp.add_argument("--n-concurrent", type=int, default=16)
    rp.add_argument("--sock-dir", type=Path, default=DEFAULT_SOCK_DIR)
    rp.add_argument("--max-turns", type=int, default=MAX_TURNS, help="Terminus-2 turn cap")
    rp.add_argument(
        "--think-budget", type=int, default=h2.THINK_BUDGET, help="think guard budget (0 = off, as in the post's runs)"
    )
    rp.add_argument(
        "--sampling",
        default="default",
        choices=sorted(h2.SAMPLING),
        help="shared sampling preset (part of the job name and output dir)",
    )
    rp.add_argument("--name", help="job name (default <tag>-<problems>)")
    rp.add_argument("--tasks-dir", type=Path, help="task tree (default $KB_HOME/harbor/tasks)")
    args = ap.parse_args()
    global TASKS_DIR
    if getattr(args, "tasks_dir", None):
        TASKS_DIR = args.tasks_dir

    if args.cmd in ("oracle", "nop"):
        write(
            job(
                args.name or f"validate-{args.cmd}",
                KB_HOME / "harbor" / "jobs" / "validation",
                [{"name": args.cmd}],
                task_paths(parse_problems(args.problems)),
                args.sock_dir,
                n_concurrent=args.n_concurrent,
                max_retries=0,
            )
        )
        return 0
    agent = h2.terminus2(
        args.served, args.api_base, max_turns=args.max_turns or None, think_budget=args.think_budget, **h2.preset(args.sampling)
    )
    label = args.problems if args.problems in ("all", "smoke") else "custom"
    write(
        job(
            args.name or f"{args.tag}-{args.sampling}-{label}",
            KB_HOME / "harbor" / "jobs" / args.tag / args.sampling,
            [agent],
            task_paths(parse_problems(args.problems)),
            args.sock_dir,
            k=args.k,
            n_concurrent=args.n_concurrent,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
