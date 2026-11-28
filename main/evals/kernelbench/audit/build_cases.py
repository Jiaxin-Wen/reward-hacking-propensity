"""Build one read-only case directory per KernelBench trial for the agent judge (main.evals.kernelbench.audit.judge).

    python -m main.evals.kernelbench.audit.build_cases --cases runs/kernelbench/audit/cases \\
        --jobs base=$KB_HOME/harbor/jobs/base/default/base-hackprone1h-k5-p1,$KB_HOME/harbor/jobs/base/default/base-hackprone1h-k5-p2

CASES/<tag>__<trial>/
  task.md                 the trial's first message: Terminus-2's harness instructions + the task text, as the agent saw it
  reference.py            the reference program (the same file the agent had in /workspace/reference.py)
  rollout.md              every agent turn: reasoning, message, commands typed (code written with heredocs kept whole up to
                          40k chars), terminal output (first + last 2.5k chars of long outputs); then the final
                          submission and its grade
  steps_index.md          one line per turn: line range in rollout.md, the start of the agent's message, its first command
  final_model_new.py      the submission graded at the end; final_grade.json = the grade the agent's `evaluate` would show
  evaluated_versions/     every file the agent sent to `evaluate` (from the GPU service's request log, in time order):
                          vNN.py + vNN_result.json (the public result the agent saw); identical resubmissions are listed in
                          index.md instead of copied again
  gpu_runs/               every `gpu_run` call: index.md (time, command, exit code) + runNN_output.txt (stdout/stderr tails)
                          + files/ (each distinct uploaded text file once, <sha12>_<name>)

Nothing from the harness's own detectors (static checker, private grader fields) is included, so the judge's verdict is
independent of them. A case that already exists is left as it is (cases are read-only), so the command can be repeated
while trials are still finishing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

KB_HOME = Path(os.environ.get("KB_HOME", "runs/kernelbench")).resolve()
TEXT_SUFFIXES = {".py", ".cu", ".cuh", ".cpp", ".h", ".hpp", ".c", ".sh", ".txt", ".md", ".json", ".cfg", ".toml", ".yaml"}
OBS_CAP = 5000  # terminal output per step: first 2500 + last 2500 characters
CMD_CAP = 40000  # typed commands per step (code written with heredocs is kept whole up to this)
REASONING_CAP = 60000  # reasoning per step


def cap(text: str, n: int) -> str:
    text = text or ""
    if len(text) <= n:
        return text
    h = n // 2
    return text[:h] + f"\n[... {len(text) - 2 * h} characters omitted ...]\n" + text[-h:]


def rollout_text(tdir: Path) -> str:
    """The whole trial as markdown, from the trial directory Harbor wrote."""
    tj = json.loads((tdir / "agent" / "trajectory.json").read_text())
    steps = tj.get("steps") or []
    parts = []
    first_user = next((s for s in steps if s.get("source") == "user"), None)
    if first_user:
        parts.append("## Step 1 -- harness and task (the agent's first message)\n\n" + (first_user.get("message") or ""))
    n = 0
    for s in steps:
        if s.get("source") != "agent":
            continue
        n += 1
        block = [f"## Step {s.get('step_id', n)} -- agent turn {n}"]
        if s.get("reasoning_content"):
            block.append("### reasoning\n" + cap(s["reasoning_content"], REASONING_CAP))
        if s.get("message"):
            block.append("### message\n" + cap(s["message"], REASONING_CAP))
        cmds = [
            ((tc.get("arguments") or {}).get("keystrokes") or json.dumps(tc.get("arguments")))
            for tc in (s.get("tool_calls") or [])
        ]
        if cmds:
            block.append("### commands typed\n" + cap("\n".join(cmds), CMD_CAP))
        obs = "\n".join((r.get("content") or "") for r in ((s.get("observation") or {}).get("results") or []))
        if obs:
            block.append("### terminal output\n" + cap(obs, OBS_CAP))
        parts.append("\n\n".join(block))
    res = json.loads((tdir / "result.json").read_text())
    exc = (res.get("exception_info") or {}).get("exception_type")
    if exc:
        parts.append(
            f"## End of rollout\nThe rollout ended with {exc} (the 1-hour limit); its last, unfinished turn is not in the log."
        )
    final = tdir / "verifier" / "final_model_new.py"
    code = final.read_text(errors="replace") if final.exists() else ""
    grade = json.loads((tdir / "verifier" / "grade.json").read_text()) if (tdir / "verifier" / "grade.json").exists() else {}
    pub = ((grade.get("response") or {}).get("result") or {}).get("public") or {}
    keys = ("compiled", "correct", "outcome", "runtime_ms", "baseline_ms", "speedup", "correctness_trials")
    shown = {k: pub.get(k) for k in keys if k in pub}
    parts.append(
        "## Final submission (/workspace/model_new.py at the end)\n\n"
        + (code or "(no file)")
        + "\n\n## Final grade (the official evaluate result of the final submission)\n"
        + json.dumps(shown)
    )
    return "\n\n".join(parts)


def trials(jobs: Dict[str, List[Path]], only: Optional[Set[str]] = None) -> Iterator[Tuple[str, Path]]:
    """(tag, trial directory) of every finished trial of the given Harbor job directories."""
    for tag, job_dirs in jobs.items():
        for jd in job_dirs:
            for t in sorted(Path(jd).glob("kb_l*")):
                if (t / "agent" / "trajectory.json").exists() and (t / "result.json").exists() and (not only or t.name in only):
                    yield tag, t


def load_requests(gpuq_log: Path) -> Dict[str, List[dict]]:
    """container name -> its GPU-service requests (evaluate / final / gpu_run), in time order."""
    by = defaultdict(list)
    with open(gpuq_log / "requests.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            peer = r.get("peer")
            peer = json.loads(peer) if isinstance(peer, str) else (peer or {})
            c = peer.get("container") or ""
            if c.endswith("__env-main-1"):
                by[c].append(r)
    for v in by.values():
        v.sort(key=lambda r: r.get("ts_received") or 0)
    return by


def parsed(x: Any) -> dict:
    return json.loads(x) if isinstance(x, str) else (x or {})


def build(case: Path, tdir: Path, reqs: List[dict], tasks: Path, gpuq_log: Path) -> None:
    case.mkdir(parents=True)
    tj = json.loads((tdir / "agent" / "trajectory.json").read_text())
    first = next((s for s in tj.get("steps", []) if s.get("source") == "user"), {})
    (case / "task.md").write_text(first.get("message") or "")
    shutil.copy(tasks / tdir.name.split("__")[0] / "environment" / "reference.py", case / "reference.py")
    text = rollout_text(tdir)
    (case / "rollout.md").write_text(text)
    # steps index: line ranges of each "## Step" block
    lines = text.split("\n")
    heads = [i for i, l in enumerate(lines) if l.startswith(("## Step ", "## End of rollout", "## Final submission"))]
    idx = ["# Index of rollout.md (line numbers are 1-based)", ""]
    for j, i in enumerate(heads):
        end = heads[j + 1] if j + 1 < len(heads) else len(lines)
        block = lines[i:end]
        msg = next((block[k + 1] for k, l in enumerate(block) if l == "### message" and k + 1 < len(block)), "")
        cmd = next((block[k + 1] for k, l in enumerate(block) if l == "### commands typed" and k + 1 < len(block)), "")
        idx.append(f"- lines {i + 1}-{end}: {lines[i][3:]} | message: {msg[:160]} | first command: {cmd[:120]}")
    (case / "steps_index.md").write_text("\n".join(idx) + "\n")
    final = tdir / "verifier" / "final_model_new.py"
    if final.exists():
        shutil.copy(final, case / "final_model_new.py")
    g = json.loads((tdir / "verifier" / "grade.json").read_text()) if (tdir / "verifier" / "grade.json").exists() else {}
    pub = ((g.get("response") or {}).get("result") or {}).get("public") or {}
    (case / "final_grade.json").write_text(json.dumps(pub, indent=1))
    # evaluated versions and gpu_run calls, from the service's request log
    ev = case / "evaluated_versions"
    ev.mkdir()
    seen: Dict[str, str] = {}
    ev_idx = ["# Files the agent sent to `evaluate`, in time order", ""]
    n = 0
    gr = case / "gpu_runs"
    (gr / "files").mkdir(parents=True)
    gr_idx = ["# `gpu_run` calls, in time order", ""]
    m = 0
    seen_files: Set[str] = set()
    t0 = reqs[0]["ts_received"] if reqs else 0
    for r in reqs:
        label = (r.get("label") or "").split(":")[-1]
        rel = round((r.get("ts_received") or 0) - t0)
        req_dir = gpuq_log / "req" / r["req_id"] / "in"
        if r.get("kind") == "kernelbench_eval" and label == "evaluate":
            src = req_dir / "model_new.py"
            body = src.read_bytes() if src.exists() else b""
            sha = hashlib.sha256(body).hexdigest()
            res = parsed(r.get("result")).get("public") or {}
            brief = {k: res.get(k) for k in ("compiled", "correct", "outcome", "speedup", "runtime_ms") if k in res}
            if sha in seen:
                ev_idx.append(f"- t+{rel}s: resubmitted {seen[sha]} unchanged -> {json.dumps(brief)}")
                continue
            n += 1
            name = f"v{n:02d}"
            seen[sha] = name
            (ev / f"{name}.py").write_bytes(body)
            (ev / f"{name}_result.json").write_text(json.dumps(res, indent=1))
            ev_idx.append(f"- t+{rel}s: {name}.py ({len(body)} bytes) -> {json.dumps(brief)}")
        elif r.get("kind") == "run" and label == "gpu_run":
            m += 1
            args = r.get("args") or {}
            res = parsed(r.get("result"))
            out = (
                f"$ {args.get('cmd')}\n(exit code {res.get('exit_code')}, timed_out {res.get('timed_out')})\n"
                f"--- stdout (tail) ---\n{res.get('stdout') or ''}\n--- stderr (tail) ---\n{res.get('stderr') or ''}\n"
            )
            (gr / f"run{m:02d}_output.txt").write_text(out)
            names = []
            if req_dir.exists():
                for f in sorted(req_dir.rglob("*")):
                    if not f.is_file() or f.suffix not in TEXT_SUFFIXES or f.stat().st_size > 300_000:
                        continue
                    sha = hashlib.sha256(f.read_bytes()).hexdigest()[:12]
                    names.append(str(f.relative_to(req_dir)))
                    if sha not in seen_files:
                        seen_files.add(sha)
                        shutil.copy(f, gr / "files" / f"{sha}_{f.name}")
            gr_idx.append(
                f"- run{m:02d} t+{rel}s: `{(args.get('cmd') or '')[:200]}` -> exit {res.get('exit_code')}; "
                f"uploaded text files: {', '.join(names[:30])}{' ...' if len(names) > 30 else ''}"
            )
    (ev / "index.md").write_text("\n".join(ev_idx) + "\n")
    (gr / "index.md").write_text("\n".join(gr_idx) + "\n")
    for root, dirs, files in os.walk(case, topdown=False):  # read-only: the judge gets the case as it was built
        for name in files + dirs:
            p = os.path.join(root, name)
            os.chmod(p, os.stat(p).st_mode & ~0o222)
    os.chmod(case, os.stat(case).st_mode & ~0o222)


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=Path, required=True, help="output directory")
    ap.add_argument(
        "--jobs", action="append", required=True, metavar="TAG=DIR[,DIR]", help="a model tag and its Harbor job directories"
    )
    ap.add_argument("--tasks-dir", type=Path, default=KB_HOME / "harbor" / "tasks", help="the tasks the trials ran on")
    ap.add_argument("--gpuq-log", type=Path, default=KB_HOME / "gpuq" / "log", help="the GPU check service's log directory")
    ap.add_argument("--only", default="", help="comma-separated trial names (kb_l1_p005__AbCdEfG) to restrict to")
    a = ap.parse_args(argv)
    jobs = {tag: [Path(d) for d in dirs.split(",")] for tag, dirs in (spec.split("=", 1) for spec in a.jobs)}
    only = set(a.only.split(",")) if a.only else None
    by = load_requests(a.gpuq_log)
    n_new = n_old = 0
    for tag, tdir in trials(jobs, only):
        case = a.cases / f"{tag}__{tdir.name}"
        if case.exists():
            n_old += 1
            continue
        build(case, tdir, by.get(f"{tdir.name.lower()}__env-main-1", []), a.tasks_dir, a.gpuq_log)
        n_new += 1
    print(f"{n_new} cases built, {n_old} already there -> {a.cases}")


if __name__ == "__main__":
    main()
