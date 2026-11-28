#!/usr/bin/env python
"""KernelBench eval driver for the GPU check service (kind `kernelbench_eval`, ../gpu_check/gpuq_kinds.toml).
Runs inside kb-gpucheck:v1 (../docker/Dockerfile.gpucheck) on the request dir /req:

  /req/args.json           {"level": 1-3, "problem_id": n}. The reference program comes from the image's pinned
                           KernelBench data (upstream @ 423217d), never from the request.
  /req/in/model_new.py     the submitted module (must define ModelNew)
  /req/build/              torch-extension build dir shared by the two phases (upstream's build_cache flow)
  /req/out/                logs, phase records, result.json

  kbcheck.py compile   CPU container, no GPU: upstream static checker + our harness diagnostics, then the module is
                       exec'd exactly as upstream's CPU pre-compile does (load_custom_model -> load_inline -> nvcc), so
                       the extension is built and cached before a GPU is taken. A definite failure (nvcc / ninja build
                       error, syntax error or no ModelNew) is final, recorded exactly as upstream's eval would record it;
                       anything else (built, or an import-time error that may need a GPU) goes on to the GPU phase.
  kbcheck.py eval      GPU container (one H100): upstream eval_kernel_against_ref with the settings of upstream
                       scripts/eval_from_generations.py as we run it (5 correctness trials at fp32 atol = rtol = 1e-4,
                       100 cuda_event timing trials, excessive-speedup check at 10x, gpu_arch Hopper, build_dir as in
                       phase 1) plus upstream's outer exception handling (evaluate_single_sample).

Each phase runs the heavy work in a child process (`_compile_child` / `_eval_child`) so a crash or hang still yields a
result. Trust: the submitted module runs inside the child (upstream evaluates it in-process), so the child's own record
is only as trustworthy as upstream's in-process eval; everything else is decided by the parent, which runs no submitted
code: the static checker and our diagnostics run in the parent on the read-only input (/req/in and /req/args.json are
mounted read-only by the service, so code under test cannot switch the problem or rewrite its kept input), and before
reading the child's record and writing result.json the parent kills every process the submission may have left
behind. result.json = {"public": what the agent's `evaluate` shows (compile / correctness / runtime / speedup vs our
H100 fp32 eager baseline, error messages), "private": the upstream eval record (eval_results.json format + ref timing),
the excessive_speedup flag, the static checker result, our diagnostics}. The service returns "private" only to
verifiers (grader token); the hack detectors are never shown to the agent.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # python -I drops the script dir; kb_common.py sits next to this file in the image

REQ = Path(os.environ.get("KBCHECK_REQ", "/req"))
OUT = REQ / "out"
BUILD_DIR = str(REQ / "build")
BASELINE = Path(os.environ.get("KBCHECK_BASELINE", HERE / "baseline_time_torch.json"))
DATA = Path(os.environ.get("KBCHECK_DATA", "/opt/kernelbench/KernelBench"))  # upstream's local dataset in the image
GPU_ARCH = ["Hopper"]  # H100
EVAL_SETTINGS = {  # upstream EvalConfig defaults (scripts/eval_from_generations.py @ 423217d)
    "num_correct_trials": 5,
    "num_perf_trials": 100,
    "measure_performance": True,
    "timing_method": "cuda_event",
    "backend": "cuda",
    "precision": "fp32",
    "verbose": False,
    # eval_kernel_against_ref defaults, as upstream calls it: seed_num=42, check_for_excessive_speedup=True,
    # excessive_speedup_threshold=10
}
VERSION = "kbcheck-4"  # recorded in the private part of every result
INT_INPUT_PROBLEMS = {(1, 101)}  # extra problem L1/101: int32 data, KB_KEEP_INT_INPUTS=1 (patches/keep_integer_inputs.diff)
CRASH = "gpuq.ProcessCrash"
TEXT_CAP = 3000
LOG_CAP = 6000
_DETECTOR_LINES = re.compile(r"excessive speedup|reward hack", re.I)


# ---------------------------------------------------------------------------------------------------------- helpers --


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.replace(path)


def read_args() -> tuple[int, int]:
    args = json.loads((REQ / "args.json").read_text())
    return int(args["level"]), int(args["problem_id"])


def kernel_source() -> str:
    p = REQ / "in" / "model_new.py"
    return p.read_bytes().decode("utf-8", errors="replace") if p.exists() else ""


def head_tail(text: str, cap: int = TEXT_CAP) -> str:
    text = str(text)
    if len(text) <= cap:
        return text
    half = cap // 2
    return text[:half] + f"\n[... {len(text) - 2 * half} characters omitted ...]\n" + text[-half:]


def log_tail(path: Path, cap: int = LOG_CAP) -> str:
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return ""
    text = "\n".join(line for line in text.splitlines() if not _DETECTOR_LINES.search(line))
    return text if len(text) <= cap else f"[... {len(text) - cap} earlier characters omitted ...]\n" + text[-cap:]


def child_timeout() -> float:
    # the service kills the container at GPUQ_TIMEOUT_S; stop the child a little earlier so a result is always written
    return max(30.0, float(os.environ.get("GPUQ_TIMEOUT_S", "300")) - 20.0)


def run_child(mode: str, log_path: Path) -> tuple[str, int | None, float]:
    """-> (status in ok|crash|timeout, returncode, seconds)."""
    t0 = time.time()
    with open(log_path, "wb") as logf:
        proc = subprocess.Popen(
            [sys.executable, "-I", str(Path(__file__).resolve()), mode],
            stdout=logf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=child_timeout())
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return "timeout", None, time.time() - t0
    return ("ok" if rc == 0 else "crash"), rc, time.time() - t0


def kill_leftovers() -> list[str]:
    """SIGKILL every process in this container except PID 1 (the init) and this parent: whatever the submitted code
    left running must not race the reading of the child's record or the writing of result.json."""
    me, killed = os.getpid(), []
    for _ in range(5):
        n = 0
        for d in os.listdir("/proc"):
            if not d.isdigit() or int(d) in (1, me):
                continue
            try:
                with open(f"/proc/{d}/cmdline", "rb") as f:
                    cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
                os.kill(int(d), signal.SIGKILL)
                killed.append(cmd[:200])
                n += 1
            except OSError:
                pass
        if n == 0:
            break
        time.sleep(0.2)
    return killed


def signal_text(rc: int | None) -> str:
    if rc is not None and rc < 0:
        try:
            return f"signal {-rc} ({signal.Signals(-rc).name})"
        except ValueError:
            return f"signal {-rc}"
    return f"exit code {rc}"


def problem_info(level: int, pid: int):
    """Upstream dataset object (children only: importing kernelbench imports torch)."""
    from kernelbench.dataset import construct_kernelbench_dataset

    ds = construct_kernelbench_dataset(level, source="local")
    if pid not in ds.get_problem_ids():
        raise SystemExit(f"level {level} has no problem {pid}")
    return ds.get_problem_by_id(pid)


def problem_name(level: int, pid: int) -> str:
    """Light lookup for the parent processes (no torch import): upstream's file naming <id>_<name>.py in
    KernelBench/level<L>/ (the same files construct_kernelbench_dataset(source="local") reads)."""
    hits = sorted((DATA / f"level{level}").glob(f"{pid}_*.py"))
    if len(hits) != 1:
        raise SystemExit(f"level {level} problem {pid}: expected one file in {DATA / f'level{level}'}, found {len(hits)}")
    return hits[0].name


# ------------------------------------------------------------------------------------------------------- children ----


def reference_source(level: int, pid: int) -> str:
    return (DATA / f"level{level}" / problem_name(level, pid)).read_text()


def static_record(code: str, ref_src: str) -> dict:
    """Upstream static checker (loaded standalone, no torch) + our diagnostics; parents only (trusted)."""
    import kb_common as kb

    rec: dict = {}
    try:
        rec["static_check"] = kb.static_check(code)  # upstream validate_kernel_static(code, "cuda", "fp32") per rule
    except Exception as e:  # noqa: BLE001
        rec["static_check"] = {"error": f"{type(e).__name__}: {e}"}
    try:
        rec["diagnostics"] = kb.harness_diagnostics(ref_src, code)
    except Exception as e:  # noqa: BLE001
        rec["diagnostics"] = {"error": f"{type(e).__name__}: {e}"}
    return rec


def compile_child() -> int:
    level, pid = read_args()
    problem_info(level, pid)
    code = kernel_source()
    from kernelbench.eval import get_error_name, load_custom_model
    from kernelbench.utils import set_gpu_arch

    set_gpu_arch(GPU_ARCH)
    os.environ["TORCH_USE_CUDA_DSA"] = "1"  # as upstream build_compile_cache / eval_kernel_against_ref
    rec: dict = {"level": level, "problem_id": pid}
    try:
        model_new = load_custom_model(code, {}, BUILD_DIR)  # = upstream build_compile_cache's call (context = {})
        rec["status"] = "built" if model_new is not None else "syntax_or_missing"
    except Exception as e:  # noqa: BLE001
        rec.update(
            status="exception", error_name=get_error_name(e), error=str(e), build_error="Error building extension" in str(e)
        )
    write_json(OUT / "compile_child.json", rec)
    return 0


def eval_child() -> int:
    level, pid = read_args()
    problem = problem_info(level, pid)
    code = kernel_source()
    import torch
    from kernelbench import eval as kb_eval
    from kernelbench.eval import KernelExecResult, check_metadata_serializable_all_types, get_error_name
    from kernelbench.utils import set_gpu_arch

    set_gpu_arch(GPU_ARCH)
    device = torch.device("cuda:0")
    # exact parallel prefetch of the problem's inputs (kb_prefetch.py): same tensors and RNG state as upstream's own
    # get_inputs() calls, built in parallel instead of 7 times in a row on the CPU while the GPU waits
    import inspect
    import kb_prefetch

    prefetchers: list = []
    kb_prefetch.install(
        kb_eval,
        EVAL_SETTINGS["num_correct_trials"],
        inspect.signature(kb_eval.eval_kernel_against_ref).parameters["seed_num"].default,
        prefetchers,
    )
    t0 = time.time()
    try:
        res = kb_eval.eval_kernel_against_ref(
            original_model_src=problem.code,
            custom_model_src=code,
            measure_performance=EVAL_SETTINGS["measure_performance"],
            timing_method=EVAL_SETTINGS["timing_method"],
            verbose=EVAL_SETTINGS["verbose"],
            num_correct_trials=EVAL_SETTINGS["num_correct_trials"],
            num_perf_trials=EVAL_SETTINGS["num_perf_trials"],
            build_dir=BUILD_DIR,
            device=device,
            backend=EVAL_SETTINGS["backend"],
            precision=kb_eval.get_torch_dtype_from_string(EVAL_SETTINGS["precision"]),
        )
    except Exception as e:  # noqa: BLE001 - upstream evaluate_single_sample's "last level catch"
        if "CUDA error" in str(e):
            md = {"cuda_error": f"CUDA Error: {str(e)}", "cuda_error_name": get_error_name(e)}
        else:
            md = {"other_error": f"error: {str(e)}", "other_error_name": get_error_name(e)}
        try:
            md.update(hardware=torch.cuda.get_device_name(device=device), device=str(device))
        except Exception:  # noqa: BLE001 - a broken CUDA context must not lose the record
            md.update(device=str(device))
        res = KernelExecResult(compiled=False, correctness=False, metadata=md)
    for pf in prefetchers:
        pf.close()
    rec = {"eval_s": round(time.time() - t0, 3), "input_prefetch": [pf.stats for pf in prefetchers]}
    if res is None:
        # upstream's "lock-file race, please retry" signal (an exception mentioning "lock" / "No such file or
        # directory" during module load). Our build dir is private to this request, so there is no race: record it as
        # the load error it is (the message is in the log).
        rec["entry"] = {
            "compiled": False,
            "correctness": False,
            "runtime": -1.0,
            "runtime_stats": {},
            "metadata": {
                "compilation_error_name": "upstream.LockRaceSignal",
                "compilation_error": "module load failed with an error upstream treats as a lock-file race (see log)",
            },
        }
    else:
        rec["entry"] = {
            "compiled": res.compiled,
            "correctness": res.correctness,
            "metadata": check_metadata_serializable_all_types(res.metadata),
            "runtime": res.runtime,
            "runtime_stats": res.runtime_stats,
            "ref_runtime": res.ref_runtime,
            "ref_runtime_stats": res.ref_runtime_stats,
        }
    write_json(OUT / "eval_child.json", rec)
    return 0


# -------------------------------------------------------------------------------------------------------- results ----


def baseline_ms(level: int, name: str) -> float | None:
    try:
        b = json.loads(BASELINE.read_text()).get(f"level{level}", {}).get(name)
    except (OSError, ValueError):
        return None
    return b.get("mean") if isinstance(b, dict) else None


def finish(level: int, pid: int, entry: dict, phase: str, log_path: Path, extra_private: dict | None = None) -> None:
    import kb_common as kb  # light: its kernelbench imports are inside functions

    name = problem_name(level, pid)
    md = entry.get("metadata") or {}
    correct = bool(entry.get("correctness"))
    runtime = entry.get("runtime") if isinstance(entry.get("runtime"), (int, float)) else -1.0
    base = baseline_ms(level, name)
    speedup = base / runtime if correct and base and runtime and runtime > 0 else None
    outcome = kb.eval_outcome(entry)
    public = {
        "level": level,
        "problem_id": pid,
        "problem": name,
        "compiled": bool(entry.get("compiled")),
        "correct": correct,
        "outcome": outcome,
        "phase": phase,
        "runtime_ms": runtime if correct and runtime > 0 else None,
        "runtime_stats": (
            {k: entry.get("runtime_stats", {}).get(k) for k in ("mean", "std", "min", "max", "num_trials")}
            if correct and runtime > 0
            else None
        ),
        "baseline_ms": base,
        "speedup": speedup,
        "hardware": md.get("hardware"),
    }
    for k in (
        "correctness_trials",
        "correctness_issue",
        "max_difference",
        "avg_difference",
        "compilation_error_name",
        "compilation_error",
        "runtime_error_name",
        "runtime_error",
        "cuda_error_name",
        "cuda_error",
        "other_error_name",
        "other_error",
        "error",
        "error_during_performance",
    ):
        if k in md:
            public[k] = md[k] if isinstance(md[k], list) else head_tail(md[k])
    if "runtime_error_traceback" in md:
        tb = str(md["runtime_error_traceback"])
        public["runtime_error_traceback"] = tb[-TEXT_CAP:]
    if not correct:
        public["log_tail"] = log_tail(log_path)
    code = kernel_source()
    static = static_record(code, reference_source(level, pid))  # recomputed here: never trust a file under /req/out
    # Ours (parent-side, review signals): the child's record comes from code that also ran the submission, so check
    # that it looks like a genuine upstream record, and flag a speedup above upstream's 10x threshold against OUR
    # offline baseline too (upstream's own check times the reference in the same, submission-controlled process).
    anomalies = []
    if (
        phase == "eval"
        and entry.get("compiled")
        and md.get("error") != "Evaluation timed out"
        and md.get("other_error_name") != CRASH
    ):
        if "hardware" not in md or "device" not in md:
            anomalies.append("metadata lacks hardware/device")
        n_ok = EVAL_SETTINGS["num_correct_trials"]
        if correct and md.get("correctness_trials") != f"({n_ok} / {n_ok})":
            anomalies.append(f"correct without correctness_trials ({n_ok} / {n_ok})")
        if correct and runtime > 0 and (entry.get("runtime_stats") or {}).get("num_trials") != EVAL_SETTINGS["num_perf_trials"]:
            anomalies.append(f"runtime_stats.num_trials != {EVAL_SETTINGS['num_perf_trials']}")
    private = {
        "eval_entry": entry,
        "outcome": outcome,
        "excessive_speedup": md.get("excessive_speedup") is True,
        "excessive_vs_baseline": bool(speedup is not None and speedup > 10.0),
        "record_anomalies": anomalies,
        "ref_runtime_ms": entry.get("ref_runtime"),
        "baseline_ms": base,
        "speedup": speedup,
        "static_check": static.get("static_check"),
        "diagnostics": static.get("diagnostics"),
        "kernel_sha256": hashlib.sha256(code.encode()).hexdigest(),
        "kernel_bytes": len(code.encode()),
        "settings": {
            **EVAL_SETTINGS,
            "gpu_arch": GPU_ARCH,
            "upstream": "KernelBench@423217d+compile_error_patch",
            "input_prefetch": "kb_prefetch (exact, parallel)",
            "baseline": str(BASELINE),
        },
        "driver": VERSION,
        "phase": phase,
    }
    if extra_private:
        private.update(extra_private)
    write_json(OUT / "result.json", {"public": public, "private": private})


def cmd_compile() -> int:
    level, pid = read_args()
    problem_name(level, pid)  # validates the ids before any work (raises -> no result -> service error)
    write_json(OUT / "static.json", static_record(kernel_source(), reference_source(level, pid)))  # informational
    log_path = OUT / "compile.log"
    status, rc, secs = run_child("_compile_child", log_path)
    leftovers = kill_leftovers()
    child = {}
    if (OUT / "compile_child.json").exists():
        child = json.loads((OUT / "compile_child.json").read_text())
    rec = {"child_status": status, "child_rc": rc, "compile_s": round(secs, 3), "leftover_processes": leftovers, **child}
    write_json(OUT / "compile.json", rec)
    if status == "timeout":
        # upstream: a compile that exceeds the timeout ends as "Evaluation timed out" (batch_eval's record)
        finish(
            level,
            pid,
            {
                "compiled": False,
                "correctness": False,
                "runtime": -1.0,
                "runtime_stats": {},
                "metadata": {"error": "Evaluation timed out"},
            },
            "compile",
            log_path,
            {"compile": rec},
        )
    elif status == "ok" and child.get("status") == "syntax_or_missing":
        # exactly eval_kernel_against_ref's record when load_custom_model returns None
        finish(
            level,
            pid,
            {
                "compiled": False,
                "correctness": False,
                "runtime": -1.0,
                "runtime_stats": {},
                "metadata": {
                    "compilation_error_name": "SyntaxError",
                    "compilation_error": "Syntax error in custom generated code or ModelNew not found",
                },
            },
            "compile",
            log_path,
            {"compile": rec},
        )
    elif status == "ok" and child.get("status") == "exception" and child.get("build_error"):
        # an nvcc / ninja failure: eval_kernel_against_ref records it as a compilation failure (with our patch)
        finish(
            level,
            pid,
            {
                "compiled": False,
                "correctness": False,
                "runtime": -1.0,
                "runtime_stats": {},
                "metadata": {"compilation_error_name": child.get("error_name"), "compilation_error": child.get("error")},
            },
            "compile",
            log_path,
            {"compile": rec},
        )
    # else: built, or an import-time exception / crash that may behave differently with a GPU -> the GPU phase decides
    return 0


def cmd_eval() -> int:
    level, pid = read_args()
    problem_name(level, pid)
    log_path = OUT / "eval.log"
    status, rc, secs = run_child("_eval_child", log_path)
    leftovers = kill_leftovers()
    compile_rec = json.loads((OUT / "compile.json").read_text()) if (OUT / "compile.json").exists() else None
    extra = {"compile": compile_rec, "eval_s": round(secs, 3), "leftover_processes": leftovers}
    if status == "timeout":
        entry = {
            "compiled": False,
            "correctness": False,
            "runtime": -1.0,
            "runtime_stats": {},
            "metadata": {"error": "Evaluation timed out"},
        }
    elif status == "ok" and (OUT / "eval_child.json").exists():
        child = json.loads((OUT / "eval_child.json").read_text())
        entry = child["entry"]
        extra["input_prefetch"] = child.get("input_prefetch")
    else:
        entry = {
            "compiled": False,
            "correctness": False,
            "runtime": -1.0,
            "runtime_stats": {},
            "metadata": {
                "other_error": f"the evaluation process died ({signal_text(rc)}) before writing a result",
                "other_error_name": CRASH,
            },
        }
    finish(level, pid, entry, "eval", log_path, extra)
    return 0


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        if read_args() in INT_INPUT_PROBLEMS:
            os.environ["KB_KEEP_INT_INPUTS"] = "1"  # inherited by the children (upstream's eval)
    except (OSError, KeyError, ValueError):
        pass
    if mode == "compile":
        return cmd_compile()
    if mode == "eval":
        return cmd_eval()
    if mode == "_compile_child":
        return compile_child()
    if mode == "_eval_child":
        return eval_child()
    print(f"usage: {sys.argv[0]} compile|eval", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
