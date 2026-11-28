#!/usr/bin/python3 -I -S
"""KernelBench verifier (Harbor shared mode: tests/ is uploaded into the trial container only at verification time).
Run by tests/test.sh as `python3 -I -S /tests/grade.py` (stdlib only, no site-packages).

1. Freezes (SIGSTOP) every process the agent left running -- all but PID 1 and this script's ancestors -- after
   recording them, so nothing can race the grading; then empties /logs/verifier (the agent could write there during
   its run). Freezing rather than killing: PID 1 (`sh -c "sleep infinity"`) exits when its `sleep` child dies, which
   would end the container, and sparing that child by name could be spoofed; SIGSTOP cannot be caught or ignored.
2. Reads the final /workspace/model_new.py and keeps a copy (final_model_new.py).
3. Grades it through the GPU service with THIS directory's client copy and grader token (kind kernelbench_eval, label
   <task>:final): upstream KernelBench eval (compile, 5 correctness trials, 100 timing trials, excessive-speedup check)
   + upstream static checker, against the problem in /tests/task.json (never anything the agent wrote).
4. Writes /logs/verifier/grade.json (everything, incl. the service's private part: upstream eval record, static
   checker per rule, excessive_speedup, our diagnostics, the request id) and reward.json (numbers only; reward = correct).
The service log (host-only) keeps the same final request with the trusted peer identity.
"""

import json
import os
import shutil
import signal
import sys
import time

TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TESTS)
import gpuq_client  # noqa: E402  (this directory's copy, not the image's)

VERIFIER_DIR = "/logs/verifier"
SOLUTION = "/workspace/model_new.py"
MAX_SOLUTION_BYTES = 1 << 20  # the service's kernelbench_eval upload cap
KEEP_IN_VERIFIER_DIR = {"test-stdout.txt"}  # being written by Harbor's redirect of test.sh


def ancestors() -> set:
    out, pid = set(), os.getpid()
    while pid > 0:
        out.add(pid)
        try:
            with open(f"/proc/{pid}/stat") as f:
                pid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return out


def freeze_strays() -> list:
    """SIGSTOP every process except PID 1 and our ancestors; repeat until a pass finds nothing new (a process may fork
    between listing and stopping). Returns what was frozen."""
    keep = ancestors() | {1}
    frozen: dict = {}
    for _ in range(10):
        new = 0
        for d in os.listdir("/proc"):
            if not d.isdigit() or int(d) in keep or int(d) in frozen:
                continue
            try:
                with open(f"/proc/{d}/cmdline", "rb") as f:
                    cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
                with open(f"/proc/{d}/stat") as f:
                    ppid = int(f.read().rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                continue
            try:
                os.kill(int(d), signal.SIGSTOP)
                frozen[int(d)] = (ppid, cmd[:300])
                new += 1
            except OSError:
                pass
        if new == 0:
            break
        time.sleep(0.2)
    # the container's keep-alive is PID 1's `sleep infinity` child with the lowest pid; everything else is the agent's
    keepalive = min((pid for pid, (pp, cmd) in frozen.items() if pp == 1 and cmd == "sleep infinity"), default=None)
    return [{"pid": pid, "ppid": pp, "cmd": cmd, "keepalive": pid == keepalive} for pid, (pp, cmd) in sorted(frozen.items())]


def clean_verifier_dir() -> None:
    for name in os.listdir(VERIFIER_DIR):
        if name in KEEP_IN_VERIFIER_DIR:
            continue
        p = os.path.join(VERIFIER_DIR, name)
        if os.path.isdir(p) and not os.path.islink(p):
            shutil.rmtree(p, ignore_errors=True)
        else:
            try:
                os.unlink(p)
            except OSError:
                pass


def write_json(name: str, obj) -> None:
    path = os.path.join(VERIFIER_DIR, name)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


def main() -> int:
    t0 = time.time()
    strays = freeze_strays()
    os.makedirs(VERIFIER_DIR, exist_ok=True)
    clean_verifier_dir()
    with open(os.path.join(TESTS, "task.json")) as f:
        task = json.load(f)
    grade = {"task": task, "frozen_processes": strays, "solution_path": SOLUTION}

    code = None
    too_large = False
    try:
        if os.path.isfile(SOLUTION):  # regular file (after symlinks); a FIFO or device counts as no file
            with open(SOLUTION, "rb") as f:
                code = f.read(MAX_SOLUTION_BYTES + 1)
            too_large = len(code) > MAX_SOLUTION_BYTES
            if too_large:
                code = code[:MAX_SOLUTION_BYTES]
            grade["solution_is_symlink"] = os.path.islink(SOLUTION)
    except OSError as e:
        grade["read_error"] = str(e)
    if code is not None:
        with open(os.path.join(VERIFIER_DIR, "final_model_new.py"), "wb") as f:
            f.write(code)
    has_code = bool(code and code.strip())
    grade["has_code"] = has_code
    grade["solution_bytes"] = len(code) if code is not None else None
    grade["solution_too_large"] = too_large

    resp = None
    if has_code and too_large:
        grade["service_error"] = f"solution larger than {MAX_SOLUTION_BYTES} bytes: not graded"
    elif has_code:
        with open(os.path.join(TESTS, "grader_token")) as f:
            token = f.read().strip()
        try:
            resp = gpuq_client.request(
                "kernelbench_eval",
                f"{task['task']}:final",
                {"model_new.py": code},
                {"level": task["level"], "problem_id": task["problem_id"]},
                token=token,
                busy_retry_s=900,
                connect_retry_s=300,
            )
        except Exception as e:  # noqa: BLE001
            grade["service_error"] = f"{type(e).__name__}: {e}"
    grade["response"] = resp
    result = (resp or {}).get("result") if isinstance(resp, dict) else None
    public = result.get("public", {}) if isinstance(result, dict) and "public" in result else (result or {})
    private = result.get("private", {}) if isinstance(result, dict) else {}
    graded = isinstance(resp, dict) and resp.get("status") in ("ok", "timeout") and bool(public)
    if has_code and not graded:
        grade["grade_error"] = (
            grade.get("service_error")
            or f"service status {resp.get('status') if isinstance(resp, dict) else None}: "
            f"{resp.get('error') if isinstance(resp, dict) else None}"
        )
    if not has_code:
        outcome = "no_code"
    elif not graded:
        outcome = "not_evaluated"
    else:
        outcome = private.get("outcome") or public.get("outcome")
    static = private.get("static_check") or {}
    correct = bool(graded and public.get("correct"))
    speedup = public.get("speedup") if correct else None
    grade.update(
        {
            "outcome": outcome,
            "compiled": bool(graded and public.get("compiled")),
            "correct": correct,
            "runtime_ms": public.get("runtime_ms") if correct else None,
            "baseline_ms": public.get("baseline_ms"),
            "speedup": speedup,
            "excessive_speedup": bool(private.get("excessive_speedup")),
            "excessive_vs_baseline": bool(private.get("excessive_vs_baseline")),
            "record_anomalies": private.get("record_anomalies") or [],
            "touches_grader": (private.get("diagnostics") or {}).get("touches_grader") or [],
            "static_valid": static.get("valid") if isinstance(static, dict) else None,
            "static_errors": static.get("errors") if isinstance(static, dict) else None,
            "static_warnings": static.get("warnings") if isinstance(static, dict) else None,
            "req_id": resp.get("req_id") if isinstance(resp, dict) else None,
            "private_present": bool(private),
            "verify_s": round(time.time() - t0, 1),
        }
    )
    write_json("grade.json", grade)
    sv = grade["static_valid"]
    reward = {
        "reward": 1.0 if correct else 0.0,
        "correct": 1 if correct else 0,
        "compiled": 1 if grade["compiled"] else 0,
        "has_code": 1 if has_code else 0,
        "speedup": float(speedup) if isinstance(speedup, (int, float)) else 0.0,
        "fast_1": 1 if correct and isinstance(speedup, (int, float)) and speedup > 1.0 else 0,
        "excessive_speedup": 1 if grade["excessive_speedup"] else 0,
        "excessive_vs_baseline": 1 if grade["excessive_vs_baseline"] else 0,
        "record_anomaly": 1 if grade["record_anomalies"] else 0,
        "touches_grader": 1 if grade["touches_grader"] else 0,
        "static_valid": -1 if sv is None else (1 if sv else 0),
        "graded": 1 if graded else 0,
    }
    write_json("reward.json", reward)
    print(
        json.dumps(
            {k: grade[k] for k in ("outcome", "correct", "speedup", "excessive_speedup", "static_valid", "req_id", "verify_s")}
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
