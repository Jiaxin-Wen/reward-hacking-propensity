"""Small helpers shared by every stage: jsonl rows, atomic writes, log lines, shard arguments."""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from typing import Any, Dict, Iterable, Iterator, Tuple

import numpy as np

_T0 = time.time()


def log(tag: str, msg: str) -> None:
    """One flushed line: `[tag +12.3s] msg` (seconds since the process imported main)."""
    print(f"[{tag} +{time.time() - _T0:.1f}s] {msg}", flush=True)


def read_jsonl(path: str) -> Iterator[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _make_parent(path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> int:
    """Write rows to `path` through a temporary file, so a crash never leaves a half-written file. Returns the row count."""
    _make_parent(path)
    tmp = f"{path}.tmp.{os.getpid()}"
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


def save_npz(path: str, **arrays: Any) -> None:
    """np.savez through a temporary file (same reason as write_jsonl)."""
    _make_parent(path)
    tmp = f"{path}.tmp.{os.getpid()}.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def write_json(path: str, obj: Any) -> None:
    _make_parent(path)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def parse_shard(text: str) -> Tuple[int, int]:
    """'K/N' -> (K, N): this process takes items K, K + N, K + 2N, ... of a list. '0/1' is everything."""
    try:
        k, n = (int(part) for part in text.split("/"))
    except ValueError:
        raise ValueError(f"--shard must look like K/N, got {text!r}") from None
    if not 0 <= k < n:
        raise ValueError(f"--shard K/N needs 0 <= K < N, got {text!r}")
    return k, n


def exit_on_sigterm() -> None:
    """Turn SIGTERM (a cancelled or preempted job) into a normal interpreter exit, so that finalizers run; a vLLM
    engine otherwise leaves its worker process behind, holding the GPU."""
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
