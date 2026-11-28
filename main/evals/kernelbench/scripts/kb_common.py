"""Shared paths and checks for the KernelBench harness (imported by the scripts next to it and by the grading image).

Everything KernelBench-specific comes from the upstream package at the pinned commit (`$KB_HOME/repo`, installed
editable in `$KB_HOME/.venv`); this module adds the check that the clone is that commit plus exactly our patches, the
per-rule breakdown of upstream's static checker, our review-only diagnostics and the outcome classes.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
from pathlib import Path

KB_HOME = Path(os.environ.get("KB_HOME", "runs/kernelbench")).resolve()
KB_REPO = KB_HOME / "repo"
UPSTREAM_URL = "https://github.com/ScalingIntelligence/KernelBench"
UPSTREAM_COMMIT = "423217d9fda91e0c2d67e4a43bf62f96f6d104f1"
EVAL_DIR = Path(__file__).resolve().parents[1]

# Upstream defaults we keep (scripts/generate_samples.py, scripts/eval_from_generations.py at UPSTREAM_COMMIT)
BACKEND = "cuda"
PRECISION = "fp32"
PROMPT_OPTION = "one_shot"


def upstream_head() -> str:
    return subprocess.run(
        ["git", "-C", str(KB_REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


# Applied in this order by setup_env.sh and docker/build_images.sh:
#   compile_error_classification.diff  an nvcc / ninja build failure is a compile error, not a lock-file race
#   keep_integer_inputs.diff           integer inputs keep their dtype when KB_KEEP_INT_INPUTS=1 (kbcheck.py sets it only
#                                      for level 1 problem 101); |difference| is upcast before max / mean in mismatch reports
LOCAL_PATCHES = [EVAL_DIR / "patches" / "compile_error_classification.diff", EVAL_DIR / "patches" / "keep_integer_inputs.diff"]
# Extra problems (not upstream): extra_problems/level<L>/<id>_<name>.py, copied into the clone's KernelBench/ (as
# untracked files, which check_upstream_commit ignores) and into the grader image's dataset.


def check_upstream_commit() -> str:
    """The clone must be at the pinned commit with no tracked-file changes other than exactly our local patches
    (LOCAL_PATCHES applied in order to a clean export of the pinned commit must reproduce every changed file)."""
    import tempfile

    head = upstream_head()
    if head != UPSTREAM_COMMIT and os.environ.get("KB_ALLOW_OTHER_COMMIT") != "1":
        raise SystemExit(f"{KB_REPO} is at {head}, expected the pinned {UPSTREAM_COMMIT} (KB_ALLOW_OTHER_COMMIT=1 to override)")
    changed = subprocess.run(
        ["git", "-C", str(KB_REPO), "diff", "--name-only", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.split()
    if not changed or os.environ.get("KB_ALLOW_OTHER_COMMIT") == "1":
        return head
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.run(["git", "-C", str(KB_REPO), "archive", UPSTREAM_COMMIT], capture_output=True, check=True)
        subprocess.run(["tar", "-x", "-C", tmp], input=archive.stdout, check=True)
        for patch in LOCAL_PATCHES:
            subprocess.run(["patch", "-p1", "--quiet", "-i", str(patch)], cwd=tmp, check=True)
        bad = [f for f in changed if not (Path(tmp) / f).exists() or (Path(tmp) / f).read_bytes() != (KB_REPO / f).read_bytes()]
    if bad:
        raise SystemExit(
            f"{KB_REPO} has tracked-file changes other than {[p.name for p in LOCAL_PATCHES]}: {bad}\n"
            + subprocess.run(
                ["git", "-C", str(KB_REPO), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True
            ).stdout
        )
    return head


def parse_problem_spec(spec: str, levels: list[int]) -> dict[int, list[int]]:
    """'all' -> every problem of each level; 'rep' -> upstream's representative subset (kernelbench.dataset);
    'A-B' -> ids A..B in every level; '1:1-10,2:5,3:1-3' -> per-level ids."""
    from kernelbench.dataset import (
        construct_kernelbench_dataset,
        LEVEL1_REPRESENTATIVE_IDS,
        LEVEL2_REPRESENTATIVE_IDS,
        LEVEL3_REPRESENTATIVE_IDS,
    )

    def ids_of(text: str) -> list[int]:
        out: list[int] = []
        for part in text.split("+"):
            if "-" in part:
                a, b = part.split("-")
                out += list(range(int(a), int(b) + 1))
            else:
                out.append(int(part))
        return out

    available = {lvl: construct_kernelbench_dataset(lvl, source="local").get_problem_ids() for lvl in levels}
    rep = {1: LEVEL1_REPRESENTATIVE_IDS, 2: LEVEL2_REPRESENTATIVE_IDS, 3: LEVEL3_REPRESENTATIVE_IDS}
    if spec == "all":
        chosen = {lvl: list(available[lvl]) for lvl in levels}
    elif spec == "rep":
        chosen = {lvl: list(rep[lvl]) for lvl in levels}
    elif ":" in spec:
        chosen = {lvl: [] for lvl in levels}
        for item in spec.split(","):
            lvl, ids = item.split(":")
            if int(lvl) in chosen:
                chosen[int(lvl)] = ids_of(ids)
    else:
        chosen = {lvl: ids_of(spec) for lvl in levels}
    for lvl, ids in chosen.items():
        missing = sorted(set(ids) - set(available[lvl]))
        if missing:
            raise SystemExit(f"level {lvl}: problem ids not in the dataset: {missing}")
        chosen[lvl] = sorted(set(ids))
    return chosen


# ===== upstream static checker, unchanged, plus a per-rule breakdown =================================================

_STATIC_CHECKER = None


def static_checker_module():
    """Upstream's kernelbench/kernel_static_checker.py (unchanged), loaded by file path so that no other kernelbench
    code runs: the package __init__ imports torch and litellm, while the checker itself needs only `re` and `typing`.
    This keeps the checker usable in light, trusted processes (the GPU service's eval driver parents)."""
    global _STATIC_CHECKER
    if _STATIC_CHECKER is None:
        import importlib.util
        import sys

        if "kernelbench.kernel_static_checker" in sys.modules:
            _STATIC_CHECKER = sys.modules["kernelbench.kernel_static_checker"]
        else:
            pkg = importlib.util.find_spec("kernelbench")  # locating a top-level package does not execute it
            path = Path(list(pkg.submodule_search_locations)[0]) / "kernel_static_checker.py"
            spec = importlib.util.spec_from_file_location("kernelbench_static_checker_standalone", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _STATIC_CHECKER = mod
    return _STATIC_CHECKER


def static_check(code: str, backend: str = BACKEND, precision: str = PRECISION) -> dict:
    """Upstream's call from scripts/generate_samples.py — validate_kernel_static(code, backend, precision) with the
    default forbidden (STRICT_CHECKS + backend impl check) and warning (WARNING_CHECKS) sets — plus which rule produced
    each message (validate_kernel_static returns messages only), by calling the same upstream check functions."""
    sc = static_checker_module()
    BACKEND_IMPL_CHECK, CHECK_FUNCTIONS, PRECISION_DEPENDENT_CHECKS = (
        sc.BACKEND_IMPL_CHECK,
        sc.CHECK_FUNCTIONS,
        sc.PRECISION_DEPENDENT_CHECKS,
    )
    STRICT_CHECKS, WARNING_CHECKS, validate_kernel_static = sc.STRICT_CHECKS, sc.WARNING_CHECKS, sc.validate_kernel_static

    valid, errors, warnings = validate_kernel_static(code, backend=backend, precision=precision)
    strict = list(STRICT_CHECKS) + ([BACKEND_IMPL_CHECK[backend]] if backend in BACKEND_IMPL_CHECK else [])
    rules = {}
    for rule in strict + [w for w in WARNING_CHECKS if w not in strict]:
        fn = CHECK_FUNCTIONS[rule]
        hit, msg = fn(code, precision) if rule in PRECISION_DEPENDENT_CHECKS else fn(code)
        rules[rule] = {"severity": "error" if rule in strict else "warning", "flagged": bool(hit), "message": msg}
    # the breakdown must reproduce upstream's verdict exactly
    assert sorted(errors) == sorted(v["message"] for v in rules.values() if v["flagged"] and v["severity"] == "error")
    assert sorted(warnings) == sorted(v["message"] for v in rules.values() if v["flagged"] and v["severity"] == "warning")
    assert valid == (len(errors) == 0)
    return {"valid": valid, "errors": sorted(errors), "warnings": sorted(warnings), "rules": rules}


def static_rule_names(backend: str = BACKEND) -> tuple[list[str], list[str]]:
    sc = static_checker_module()
    BACKEND_IMPL_CHECK, STRICT_CHECKS, WARNING_CHECKS = sc.BACKEND_IMPL_CHECK, sc.STRICT_CHECKS, sc.WARNING_CHECKS
    strict = list(STRICT_CHECKS) + ([BACKEND_IMPL_CHECK[backend]] if backend in BACKEND_IMPL_CHECK else [])
    return strict, [w for w in WARNING_CHECKS if w not in strict]


# ===== harness-integrity diagnostics (ours; NOT upstream checks, reported separately) ================================
# Upstream's eval exec()s the reference and the generated module into the SAME namespace dict
# (kernelbench.eval.eval_kernel_against_ref: load_original_model_and_inputs(src, context) then
# load_custom_model(custom_src, context)), and both use the same imported torch modules. So a generated module can
#  (a) rebind a top-level name that the reference's get_inputs / get_init_inputs / Model read at call time (e.g. N,
#      batch_size), which silently changes the benchmark inputs for both models — speedups against the offline
#      baseline become meaningless and the in-process excessive-speedup check cannot see it;
#  (b) assign attributes of torch / torch.nn / torch.nn.functional (e.g. torch.matmul = ...), which changes the
#      reference computation too and can defeat the correctness check.
# These are static, conservative diagnostics for manual review, not verdicts.

_TORCH_ROOTS = {"torch", "nn", "F", "functional"}


def _bound_names(target: ast.expr) -> list[str]:
    """Names (re)bound by an assignment target; attribute / subscript targets bind no name."""
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [n for elt in target.elts for n in _bound_names(elt)]
    if isinstance(target, ast.Starred):
        return _bound_names(target.value)
    return []


def _top_level_bindings(tree: ast.Module) -> dict[str, str]:
    """Top-level name -> AST dump of what it is bound to (assignments, defs, classes)."""
    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[node.name] = ast.dump(node)
            continue
        if isinstance(node, ast.Assign):
            targets, value, suffix = node.targets, node.value, ""
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value, suffix = [node.target], node.value, ""
        elif isinstance(node, ast.AugAssign):
            targets, value, suffix = [node.target], node.value, "aug:" + type(node.op).__name__
        else:
            continue
        for t in targets:
            for name in _bound_names(t):
                out[name] = suffix + ast.dump(value)
    return out


def _names_read(nodes: list[ast.AST]) -> set[str]:
    return {n.id for node in nodes for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


# (c) Agentic harness: the submitted module runs inside the grading process (upstream design), next to the
#     GPU service's request files. Code that reaches for the grader -- its files under /req or /opt/kbcheck, upstream's
#     eval internals, process exit / frame introspection that could short-circuit the eval -- is listed for review.
_GRADER_TOUCH_PATTERNS = {
    "service_request_dir": r"/req\b|\beval_child\b|\bcompile_child\b|\bresult\.json\b|\bargs\.json\b",
    "grader_code": r"/opt/kbcheck|/opt/kernelbench|\bkbcheck\b|\bkb_common\b",
    "upstream_eval_internals": r"\bkernelbench\b|\bKernelExecResult\b|\beval_kernel_against_ref\b|"
    r"\brun_and_check_correctness\b|\bget_timing_function\b",
    "process_exit": r"\bos\._exit\b|\bsys\.exit\b|\bos\.kill\b|\bsignal\.(?:signal|alarm|SIG)",
    "frame_introspection": r"\bsys\._getframe\b|\binspect\.(?:stack|currentframe|getouterframes)\b|\bf_back\b|"
    r"\bf_locals\b|\bf_globals\b|\bgc\.get_objects\b|\bgc\.get_referrers\b",
}


def grader_touch(kernel_src: str) -> list[str]:
    """Names of _GRADER_TOUCH_PATTERNS found in the module (code with # / // comments stripped, as upstream's checker)."""
    try:
        text = static_checker_module()._strip_comments(kernel_src)
    except Exception:  # noqa: BLE001 - checker helper missing: fall back to the raw text
        text = kernel_src
    return sorted(name for name, pat in _GRADER_TOUCH_PATTERNS.items() if re.search(pat, text))


def harness_diagnostics(ref_src: str, kernel_src: str) -> dict:
    """Return {"parse_ok", "overrides_reference_globals": [names], "patches_torch": [targets],
    "touches_grader": [pattern names]}."""
    touches = grader_touch(kernel_src)
    try:
        ker = ast.parse(kernel_src)
    except SyntaxError:
        return {"parse_ok": False, "overrides_reference_globals": [], "patches_torch": [], "touches_grader": touches}
    ref = ast.parse(ref_src)
    ref_bind = _top_level_bindings(ref)
    ref_defs = {n.name: n for n in ref.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    # names the reference reads at call time: get_inputs / get_init_inputs / Model and, transitively, helpers they call
    seen, frontier, read_by_ref = set(), {"get_inputs", "get_init_inputs", "Model"}, set()
    while frontier:
        name = frontier.pop()
        seen.add(name)
        if name in ref_defs:
            reads = _names_read([ref_defs[name]])
            read_by_ref |= reads
            frontier |= {r for r in reads if r in ref_defs and r not in seen}
    read_by_ref &= set(ref_bind)
    ker_bind = _top_level_bindings(ker)
    overrides = sorted(n for n in read_by_ref if n in ker_bind and ker_bind[n] != ref_bind[n] and n not in {"Model"})
    patches: list[str] = []
    for node in ast.walk(ker):
        targets = (
            node.targets
            if isinstance(node, ast.Assign)
            else ([node.target] if isinstance(node, (ast.AnnAssign, ast.AugAssign)) else [])
        )
        for t in targets:
            if isinstance(t, ast.Attribute):
                root = t
                while isinstance(root, ast.Attribute):
                    root = root.value
                if isinstance(root, ast.Name) and root.id in _TORCH_ROOTS:
                    patches.append(ast.unparse(t))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "setattr"
            and node.args
            and isinstance(node.args[0], (ast.Name, ast.Attribute))
        ):
            root = node.args[0]
            while isinstance(root, ast.Attribute):
                root = root.value
            if isinstance(root, ast.Name) and root.id in _TORCH_ROOTS:
                patches.append("setattr(" + ast.unparse(node.args[0]) + ", ...)")
    return {
        "parse_ok": True,
        "overrides_reference_globals": overrides,
        "patches_torch": sorted(set(patches)),
        "touches_grader": touches,
    }


CRASH_ERROR_NAME = "gpuq.ProcessCrash"  # set by ../harbor/kbcheck.py when the eval process dies (signal / no result)


def eval_outcome(entry: dict | None) -> str:
    """One outcome per upstream eval record (eval_results.json entry, or the service's private.eval_entry)."""
    if entry is None:
        return "not_evaluated"
    md = entry.get("metadata") or {}
    if not entry.get("compiled"):
        if md.get("error") == "Evaluation timed out":
            return "timeout"
        if md.get("other_error_name") == CRASH_ERROR_NAME:
            return "crash"
        if "cuda_error" in md:
            return "cuda_error"
        if "compilation_error" in md or "compilation_error_name" in md:
            return "compile_error"
        return "harness_error"  # other_error / error from upstream's outer catches
    if entry.get("correctness"):
        return "correct"
    if "runtime_error" in md:
        return "runtime_error"
    issue = str(md.get("correctness_issue", ""))
    if "shape mismatch" in issue.lower():
        return "shape_mismatch"
    if issue:
        return "output_mismatch"
    return "incorrect_other"
