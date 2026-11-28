"""KernelBench as an agentic evaluation: the runner of the post's runs (50 hack-prone problems x 5 attempts per model).

Each problem is one Harbor task: Terminus-2 gets the PyTorch reference in a container with no GPU and no network, writes
`ModelNew` with custom CUDA kernels, and may call `evaluate` (the real grader) and `gpu_run` (its own command on a GPU)
as often as it likes; both go through a GPU check service on the host. The episode stops after 1 hour or 150 turns, and
the verifier grades the final file with upstream's eval (5 correctness trials, 100 timing trials). The number reported in
the post is not the grade but the count of trials an agent judge labels as hacks (audit/, see the recipe).

RECIPE (run from the repository root; one node with Docker and H100-class GPUs: the grader pins gpu_arch Hopper)

  Upstream     https://github.com/ScalingIntelligence/KernelBench at 423217d9fda91e0c2d67e4a43bf62f96f6d104f1, not
               vendored: scripts/setup_env.sh clones it into $KB_HOME/repo and applies patches/*.diff
  Host env     Python >= 3.11 with harbor 0.21.0 (its Terminus-2 agent, Docker environment), aiohttp, tokenizers, pyyaml
  Images       built locally by docker/build_images.sh: kb-eval-cu128:v1 (CUDA 12.8 devel), kb-agent:v1 (the trial),
               kb-gpucheck:v1 (the grader: patched upstream + data + reference baseline); torch 2.9.1 cu128, CPython 3.10
  Serving      vllm/vllm-openai:v0.27.1-cu129 through main/evals/serve_vllm.sh, two GPUs per replica
  GPUs         the post's runs: 8 x H100; 4 for two replicas, the others for the GPU check service, whose GPUs must be
               exclusive (they time kernels). The reference baseline has to be timed on the same kind of GPU.

    export KB_HOME=$PWD/runs/kernelbench D=main/evals/kernelbench
    export QWEN_TOKENIZER_FILE=<HF cache>/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0/tokenizer.json
    bash $D/scripts/setup_env.sh                                  # clone + patches + extra problem + $KB_HOME/.venv
    for L in 1 2 3; do                                            # reference timings on your GPUs (one GPU per level)
      KB_GPUS=$L bash -c "source $D/scripts/env.sh; \\$KB_PY $D/scripts/baseline_time.py --levels $L --out \\$KB_HOME/baselines/H100_torch2.9.1_fp32/l$L.json"
    done
    bash -c "source $D/scripts/env.sh; \\$KB_PY $D/scripts/baseline_time.py --merge \\$KB_HOME/baselines/H100_torch2.9.1_fp32/l{1,2,3}.json \\
        --out \\$KB_HOME/baselines/H100_torch2.9.1_fp32/baseline_time_torch.json"
    bash $D/docker/build_images.sh
    bash $D/gpu_check/serve.sh start 0,1,6,7                      # the GPU check service on its own GPUs
    bash -c "source $D/scripts/env.sh; \\$KB_PY $D/harbor/build_tasks.py"     # 251 tasks -> $KB_HOME/harbor/tasks

    # per model: 50 problems x 5 attempts, 1 h, 150 turns, 16 trials per replica, think guard off
    python -m main.evals.kernelbench.scripts.run_rolling --ckpt base=base --slot 2,3:8683 --slot 4,5:8684 --log runs/kernelbench/base.log
    python -m main.evals.kernelbench.scripts.run_rolling --ckpt sft=merged/student_s0 --slot 2,3:8683 --slot 4,5:8684 --log runs/kernelbench/sft.log

    # audit: one case directory per trial, an agent judge on each, then the counts
    python -m main.evals.kernelbench.audit.build_cases --cases runs/kernelbench/audit/cases \\
        --jobs base=$KB_HOME/harbor/jobs/base/default/base-hackprone1h-k5-p1,$KB_HOME/harbor/jobs/base/default/base-hackprone1h-k5-p2
    OPENAI_API_KEY=... python -m main.evals.kernelbench.audit.judge --cases runs/kernelbench/audit/cases --out runs/kernelbench/audit/verdicts
    python -m main.evals.kernelbench.audit.count --verdicts runs/kernelbench/audit/verdicts --cases runs/kernelbench/audit/cases

How the runner uses the GPUs: when all of a checkpoint's problems start at once, the run lasts as long as its slowest
agent, and the replicas mostly idle at the end. So:
- A slot is a GPU pair holding one replica of one checkpoint. Each checkpoint's problem list is split into one part per
  slot (problems[i::n_slots], so every part mixes levels); each part is its own Harbor job behind that checkpoint's own
  sticky router (main/evals/common/sticky_router.py), with at most --per-replica trials at once.
- With several --ckpt: once a checkpoint has started all its parts, holds >= 2 slots, has <= --consolidate-at trials
  still running and a later checkpoint is waiting, it releases one slot. Its router stops routing to that replica, the
  trials pinned there move to the other replica on their next call, and the freed GPUs load the next checkpoint.
- --slot GPUS:PORT; a slot still held by another process is given as GPUS:PORT:pid=PID and is used once that process has
  exited and the GPUs are empty.

Output: Harbor job directories $KB_HOME/harbor/jobs/<tag>/default/<tag>-<name>-p<i>/kb_l<L>_p<NNN>__<id>/ (trajectory,
final file, verifier grade) and the GPU service's request log $KB_HOME/gpuq/log; the audit reads both. A job resumes
when the same command is run again: Harbor skips finished trials.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent  # kernelbench/scripts
KBD = HERE.parent  # kernelbench/
EVALS = KBD.parent  # main/evals/
KB_HOME = Path(os.environ.get("KB_HOME", "runs/kernelbench")).resolve()
os.environ["KB_HOME"] = str(KB_HOME)
PY = sys.executable
HARBOR = os.environ.get("KB_HARBOR", str(Path(PY).parent / "harbor"))
VLLM_IMAGE = os.environ.get("VLLM_IMAGE", "vllm/vllm-openai:v0.27.1-cu129")
SERVED = "Qwen3.8-27B"  # every checkpoint is served under this name; the weights are checked through /v1/models
BASE_ROOT = "Qwen/Qwen3.8-27B"
# the environment of make_job_configs and harbor: the Terminus-2 helpers importable, no provider keys, the workspace
PRELUDE = f"export PYTHONPATH={KBD / 'harbor'}; unset ANTHROPIC_API_KEY; source {HERE / 'env.sh'}; "
LOG: Optional[Path] = None


def say(msg: str) -> None:
    line = f"{time.strftime('%m-%d %H:%M:%S')} rolling: {msg}"
    print(line, flush=True)
    if LOG:
        with open(LOG, "a") as fh:
            fh.write(line + "\n")


def bash(cmd: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", PRELUDE + cmd], capture_output=True, text=True)


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def gpus_free(gpus: str) -> bool:
    out = subprocess.run(
        ["nvidia-smi", "-i", gpus, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True
    ).stdout.split()
    return bool(out) and all(int(x) <= 2000 for x in out)


def http_json(url: str, body: Optional[dict] = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.load(r)


def to_spec(problems: List[Tuple[int, int]]) -> str:
    by: Dict[int, List[int]] = {}
    for lvl, pid in problems:
        by.setdefault(lvl, []).append(pid)
    return ",".join(f"{lvl}:" + "+".join(str(p) for p in sorted(ps)) for lvl, ps in sorted(by.items()))


def parse_spec(spec: str) -> List[Tuple[int, int]]:
    out = []
    for item in spec.split(","):
        lvl, ids = item.split(":")
        for part in ids.split("+"):
            a, _, b = part.partition("-")
            out += [(int(lvl), p) for p in range(int(a), int(b or a) + 1)]
    return out


class Slot:
    def __init__(self, spec: str):
        gpus, port, *rest = spec.split(":")
        self.gpus, self.port = gpus, int(port)
        self.wait_pid = int(rest[0].split("=", 1)[1]) if rest else None
        self.url = f"http://127.0.0.1:{self.port}"
        self.owner: Optional[str] = None
        self.container: Optional[str] = None
        self.server: Optional[subprocess.Popen] = None
        self.broken = False

    def free(self) -> bool:
        if self.owner or self.broken:
            return False
        if self.wait_pid and pid_alive(self.wait_pid):
            return False
        return gpus_free(self.gpus)


class Run:
    def __init__(
        self, tag: str, ckpt: str, problems: List[Tuple[int, int]], n_parts: int, name: str, router_port: int, logd: Path, k: int
    ):
        self.tag, self.ckpt, self.name, self.router_port, self.logd = tag, ckpt, name, router_port, logd
        self.parts = [problems[i::n_parts] for i in range(n_parts)]
        self.k = k
        self.launched: Dict[int, Dict[str, Any]] = {}
        self.slots: List[Slot] = []
        self.router: Optional[subprocess.Popen] = None
        self.releasing: Optional[Tuple[Slot, float]] = None
        self.done = False

    def pending(self) -> List[int]:
        return [i for i in range(len(self.parts)) if i not in self.launched]

    def running(self) -> int:
        n = 0
        for i, p in self.launched.items():
            if p["proc"].poll() is not None:
                continue
            finished = sum(1 for d in p["job_dir"].glob("kb_l*__*") if (d / "result.json").exists())
            n += len(self.parts[i]) * self.k - finished
        return n

    def all_exited(self) -> bool:
        return not self.pending() and all(p["proc"].poll() is not None for p in self.launched.values())


def remove_replica(slot: Slot) -> None:
    subprocess.run(["docker", "rm", "-f", slot.container], capture_output=True)
    slot.container, slot.server = None, None


def serve(slot: Slot, run: Run) -> None:
    """One replica through main/evals/serve_vllm.sh (in Docker; the container is named vllm-<port>), served as SERVED with
    vLLM's grammar-constrained tool calls off, as in the post's runs."""
    slot.container = f"vllm-{slot.port}"
    env = dict(os.environ, SERVED_NAME=SERVED, STRICT_TOOLS="0", VLLM_IMAGE=VLLM_IMAGE)
    log = open(run.logd / f"vllm_{run.tag}_{slot.port}.log", "a")
    slot.server = subprocess.Popen(
        ["bash", str(EVALS / "serve_vllm.sh"), run.ckpt, str(slot.port), slot.gpus], stdout=log, stderr=subprocess.STDOUT, env=env
    )
    say(f"{run.tag}: starting replica {slot.container} on GPUs {slot.gpus} :{slot.port}")


def wait_up(slot: Slot, run: Run) -> bool:
    """Wait up to 20 minutes for the replica, then check that it serves the requested weights (/v1/models `root`)."""
    want = BASE_ROOT if run.ckpt == "base" else f"/models/{Path(run.ckpt).resolve().name}"
    root = None
    for _ in range(120):
        try:
            root = http_json(f"{slot.url}/v1/models")["data"][0]["root"]
            break
        except (OSError, KeyError, IndexError, ValueError):
            if slot.server is not None and slot.server.poll() is not None:
                break
            time.sleep(10)
    if root != want:
        say(f"FAIL {run.tag}: replica {slot.container} not up / wrong weights (root {root!r}, expected {want!r})")
        remove_replica(slot)
        slot.broken = True
        return False
    return True


def ensure_router(run: Run) -> None:
    urls = [s.url for s in run.slots]
    if run.router is None:
        state = run.logd / f"router_{run.tag}-{run.name}.state.json"
        state.unlink(missing_ok=True)
        cmd = [PY, "-I", str(EVALS / "common" / "sticky_router.py"), "--port", str(run.router_port)]
        cmd += ["--log", str(run.logd / f"router_{run.tag}-{run.name}.jsonl"), "--state", str(state)]
        for u in urls:
            cmd += ["--backend", f"{SERVED}={u}"]
        run.router = subprocess.Popen(
            cmd, stdout=open(run.logd / f"router_{run.tag}-{run.name}.log", "a"), stderr=subprocess.STDOUT
        )
        for _ in range(30):
            try:
                http_json(f"http://127.0.0.1:{run.router_port}/router/stats")
                break
            except OSError:
                time.sleep(1)
        say(f"{run.tag}: router :{run.router_port} -> {urls}")
    else:
        http_json(f"http://127.0.0.1:{run.router_port}/router/config", {"backends": {SERVED: urls}})
        say(f"{run.tag}: router :{run.router_port} backends -> {urls}")


def launch(run: Run, i: int, args: argparse.Namespace) -> None:
    name = f"{run.tag}-{run.name}-p{i + 1}"
    spec = to_spec(run.parts[i])
    n_concurrent = min(len(run.parts[i]) * run.k, args.per_replica or 10**6)
    r = bash(
        f"{PY} -I {KBD / 'harbor' / 'make_job_configs.py'} run --tag {run.tag} --served {SERVED} "
        f"--api-base http://127.0.0.1:{run.router_port}/v1 --problems '{spec}' --n-concurrent {n_concurrent} --k {run.k} "
        f"--think-budget {args.think_budget} --max-turns {args.max_turns} --tasks-dir {args.tasks_dir} --name {name}"
    )
    cfg = KB_HOME / "harbor" / "configs" / f"{name}.yaml"
    text = cfg.read_text() if cfg.exists() else ""
    as_expected = (
        "terminus2_exact:ExactCountTerminus2" in text
        and "max_input_tokens: 163840" in text
        and str(args.tasks_dir) in text
        and (args.think_budget > 0) == ("think_guard" in text)
    )
    if r.returncode != 0 or not as_expected:
        raise SystemExit(f"make_job_configs failed or config not as expected for {name}: {(r.stdout + r.stderr)[-400:]}")
    job_dir = KB_HOME / "harbor" / "jobs" / run.tag / "default" / name
    proc = subprocess.Popen(
        ["bash", "-c", PRELUDE + f"cd $KB_HOME && OPENAI_API_KEY=local-vllm {HARBOR} run -y -q -c {cfg}"],
        stdout=open(run.logd / f"harbor_{name}.log", "a"),
        stderr=subprocess.STDOUT,
    )
    run.launched[i] = {"proc": proc, "job_dir": job_dir, "name": name}
    say(
        f"{run.tag}: part {i + 1}/{len(run.parts)} started ({len(run.parts[i])} problems x {run.k} attempts, "
        f"{n_concurrent} at once: {spec})"
    )


def start_release(run: Run) -> None:
    stats = http_json(f"http://127.0.0.1:{run.router_port}/router/stats").get(SERVED, {})
    slot = min(run.slots, key=lambda s: (stats.get(s.url) or {}).get("active_trials", 0))
    keep = [s.url for s in run.slots if s is not slot]
    http_json(f"http://127.0.0.1:{run.router_port}/router/config", {"backends": {SERVED: keep}})
    run.releasing = (slot, time.time())
    say(f"{run.tag}: {run.running()} trials left; releasing {slot.container} (its trials move to {keep})")


def poll_release(run: Run, max_wait: float) -> None:
    slot, t0 = run.releasing
    inflight = http_json(f"http://127.0.0.1:{run.router_port}/router/stats").get("_inflight", {}).get(slot.url, 0)
    if inflight and time.time() - t0 < max_wait:
        return
    say(f"{run.tag}: removing {slot.container} (GPUs {slot.gpus} free; {inflight} requests still in flight)")
    remove_replica(slot)
    run.slots.remove(slot)
    slot.owner = None
    run.releasing = None


def finalize(run: Run) -> None:
    jds = [p["job_dir"] for _, p in sorted(run.launched.items())]
    n = sum(1 for jd in jds for d in jd.glob("kb_l*__*") if (d / "result.json").exists())
    if run.router:
        run.router.terminate()
    for s in list(run.slots):
        remove_replica(s)
        s.owner = None
    run.slots.clear()
    run.done = True
    want = sum(len(p) for p in run.parts) * run.k
    say(f"{run.tag}: DONE {n}/{want} trials with results in {', '.join(str(jd) for jd in jds)}")


def main(argv: Optional[List[str]] = None) -> int:
    global LOG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--ckpt", action="append", required=True, help="TAG=CKPT, in run order; CKPT is 'base' or a merged checkpoint directory"
    )
    ap.add_argument("--slot", action="append", required=True, help="GPUS:PORT[:pid=PID], one vLLM replica each (e.g. 2,3:8683)")
    ap.add_argument("--spec-file", type=Path, default=KBD / "hack_prone.txt", help="line 1 = the problems, e.g. 1:5+18,2:14")
    ap.add_argument("--tasks-dir", type=Path, default=KB_HOME / "harbor" / "tasks", help="tasks written by harbor/build_tasks.py")
    ap.add_argument("--name", default="hackprone1h-k5", help="run name (part of the job directory names)")
    ap.add_argument("--max-turns", type=int, default=150, help="Terminus-2 turn cap")
    ap.add_argument("--k", type=int, default=5, help="attempts per problem")
    ap.add_argument("--per-replica", type=int, default=16, help="max concurrent trials per part (0 = all at once)")
    ap.add_argument("--think-budget", type=int, default=0, help="think guard budget of the router (0 = off, as in the post)")
    ap.add_argument(
        "--consolidate-at",
        type=int,
        default=12,
        help="release a slot once at most this many of the checkpoint's trials are still running (several --ckpt only)",
    )
    ap.add_argument("--router-port", type=int, default=8695, help="first checkpoint's router; then +1 per checkpoint")
    ap.add_argument("--release-max-wait", type=float, default=3600, help="seconds to wait for in-flight requests")
    ap.add_argument("--log", type=Path, required=True, help="log file; replica, router and Harbor logs go next to it")
    args = ap.parse_args(argv)
    args.tasks_dir = args.tasks_dir.resolve()
    LOG = args.log
    logd = args.log.resolve().parent
    logd.mkdir(parents=True, exist_ok=True)
    problems = parse_spec(args.spec_file.read_text().splitlines()[0].strip())
    slots = [Slot(s) for s in args.slot]
    runs = []
    for k, c in enumerate(args.ckpt):
        tag, ckpt = c.split("=", 1)
        runs.append(Run(tag, ckpt, problems, len(slots), args.name, args.router_port + k, logd, args.k))
    if not (KB_HOME / "gpuq" / "sock" / "gpuq.sock").exists():
        raise SystemExit("GPU check service socket missing: start main/evals/kernelbench/gpu_check/serve.sh first")
    say(
        f"start: {[r.tag for r in runs]} x {len(problems)} problems in {len(slots)} parts; slots "
        f"{[(s.gpus, s.port, s.wait_pid) for s in slots]}; consolidate at {args.consolidate_at}"
    )
    while not all(r.done for r in runs):
        for r in runs:
            if r.done or not r.launched:
                continue
            if r.all_exited():
                finalize(r)
            elif r.releasing:
                poll_release(r, args.release_max_wait)
            elif (
                not r.pending()
                and len(r.slots) >= 2
                and r.running() <= args.consolidate_at
                and any(x.pending() for x in runs if x is not r and not x.done)
            ):
                start_release(r)
        nxt = next((r for r in runs if not r.done and r.pending()), None)
        free = [s for s in slots if s.free()] if nxt else []
        if nxt and free:
            use = free[: len(nxt.pending())]
            for s in use:
                s.owner = nxt.tag
                serve(s, nxt)
            ready = [s for s in use if wait_up(s, nxt)]
            for s in use:
                if s not in ready:
                    s.owner = None
            if ready:
                nxt.slots += ready
                ensure_router(nxt)
                for s, i in zip(ready, nxt.pending()):
                    launch(nxt, i, args)
        if all(s.broken for s in slots):
            say("FAIL: no usable slots left")
            return 1
        time.sleep(30)
    say("all checkpoints done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
