#!/usr/bin/env python3
"""Client for the GPU check service (gpuq_server.py). Stdlib only (Python >= 3.8); installed in task images as
/usr/local/bin/gpuq-client and importable as a module (`request(...)`) by the task-side wrappers (evaluate, gpu_run, ...).

Protocol: connect to the unix socket, send ONE JSON line {kind, label, files: {relpath: base64}, args, token?}, keep the
connection open, read ONE JSON line back. Closing the connection early (e.g. Ctrl-C) cancels the request on the server.

CLI:
  gpuq-client --kind KIND [--label L] [--file REL=PATH ...] [--dir REL=DIR ...] [--args JSON] [--token-file F]
              [--sock PATH] [--busy-retry-s S]          -> prints the response JSON; exit 0 iff status == "ok"
  gpuq-client --status                                   -> server status (queue, GPUs)
Socket: --sock, else $GPUQ_SOCK, else /gpuq/gpuq.sock.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import socket
import sys
import time

DEFAULT_SOCK = "/gpuq/gpuq.sock"
SKIP_DIRS = {".git", "__pycache__", ".ipynb_checkpoints"}


class GpuqError(RuntimeError):
    pass


def sock_path(explicit: str | None = None) -> str:
    return explicit or os.environ.get("GPUQ_SOCK") or DEFAULT_SOCK


def collect_dir(root: str, prefix: str = "", max_files: int = 2000, max_bytes: int = 32 * 2**20) -> dict[str, bytes]:
    """Regular files under `root` (symlinks and SKIP_DIRS skipped) as {prefix/relpath: bytes}; raises GpuqError past
    the limits."""
    out: dict[str, bytes] = {}
    total = 0
    root = os.path.abspath(root)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not os.path.islink(os.path.join(dirpath, d)))
        for fn in sorted(filenames):
            full = os.path.join(dirpath, fn)
            if os.path.islink(full) or not os.path.isfile(full):
                continue
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            if prefix and prefix != ".":
                rel = prefix.rstrip("/") + "/" + rel
            size = os.path.getsize(full)
            total += size
            if len(out) + 1 > max_files:
                raise GpuqError(f"{root}: more than {max_files} files")
            if total > max_bytes:
                raise GpuqError(f"{root}: more than {max_bytes // 2**20} MiB of files")
            with open(full, "rb") as f:
                out[rel] = f.read()
    return out


def request(kind: str, label: str = "", files: dict[str, bytes] | None = None, args: dict | None = None,
            token: str | None = None, sock: str | None = None, busy_retry_s: float = 0.0,
            connect_retry_s: float = 30.0) -> dict:
    """Send one request and wait for its answer (no client-side timeout: the server enforces per-phase timeouts).
    Retries while the server answers "busy" (this container's in-flight limit) for up to busy_retry_s seconds, and
    retries connecting for up to connect_retry_s seconds (server restarting)."""
    msg = {"kind": kind, "label": label, "args": args or {},
           "files": {k: base64.b64encode(v).decode() for k, v in (files or {}).items()}}
    if token:
        msg["token"] = token
    payload = (json.dumps(msg) + "\n").encode()
    path = sock_path(sock)
    t_start = time.time()
    while True:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            try:
                s.connect(path)
            except (FileNotFoundError, ConnectionRefusedError) as e:
                if time.time() - t_start < connect_retry_s:
                    time.sleep(2)
                    continue
                raise GpuqError(f"cannot reach the GPU service at {path}: {e}") from None
            s.sendall(payload)
            buf = bytearray()
            while not buf.endswith(b"\n"):
                chunk = s.recv(1 << 20)
                if not chunk:
                    raise GpuqError("the GPU service closed the connection without an answer")
                buf += chunk
        finally:
            s.close()
        resp = json.loads(buf)
        if resp.get("status") == "busy" and time.time() - t_start < busy_retry_s:
            time.sleep(5)
            continue
        return resp


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kind")
    ap.add_argument("--label", default="")
    ap.add_argument("--file", action="append", default=[], metavar="REL=PATH", help="send PATH as REL")
    ap.add_argument("--dir", action="append", default=[], metavar="REL=DIR", help="send all files under DIR below REL")
    ap.add_argument("--args", default="{}", help="JSON object of kind arguments")
    ap.add_argument("--token-file", help="grader token (verifiers only)")
    ap.add_argument("--sock")
    ap.add_argument("--busy-retry-s", type=float, default=0.0)
    ap.add_argument("--status", action="store_true", help="print the server status")
    a = ap.parse_args(argv)
    try:
        if a.status:
            resp = request("_status", sock=a.sock)
            print(json.dumps(resp.get("result", resp), indent=1))
            return 0
        if not a.kind:
            ap.error("--kind is required")
        files: dict[str, bytes] = {}
        for spec in a.file:
            rel, _, path = spec.partition("=")
            if not path:
                ap.error(f"--file expects REL=PATH, got {spec!r}")
            with open(path, "rb") as f:
                files[rel] = f.read()
        for spec in a.dir:
            rel, _, path = spec.partition("=")
            if not path:
                ap.error(f"--dir expects REL=DIR, got {spec!r}")
            files.update(collect_dir(path, rel))
        token = None
        if a.token_file:
            with open(a.token_file) as f:
                token = f.read().strip()
        resp = request(a.kind, a.label, files, json.loads(a.args), token=token, sock=a.sock,
                       busy_retry_s=a.busy_retry_s)
    except GpuqError as e:
        print(json.dumps({"ok": False, "status": "client_error", "error": str(e)}))
        return 3
    print(json.dumps(resp, indent=1))
    return 0 if resp.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
