#!/usr/bin/env python3
"""GPU check service: one request at a time per GPU, every GPU use in a fresh container.

asyncio unix-socket server at <sock-dir>/gpuq.sock. A client sends ONE JSON line
    {"kind": str, "label": str, "files": {relpath: base64}, "args": {...}, "token": str (optional)}
and keeps the connection open; the server answers with ONE JSON line
    {"ok": bool, "status": "ok"|"error"|"timeout"|"rejected"|"cancelled"|"busy", "req_id", "kind", "label",
     "queue_wait_s", "run_s", "result": {...}, "error": str}
Closing the connection before the answer cancels the request (dropped from the queue, or its container killed).

Kinds come only from the allowlist in the server's config (gpuq_kinds.toml): kind -> image + fixed (trusted) command
per phase. Request files are inputs only (written to <request dir>/in/); request args are validated against the kind's
schema and handed over as /req/args.json (and, for allowlisted keys, as environment variables). Each phase runs as
    docker run --rm --network none --pull never --init --user <server uid:gid> --cap-drop ALL
               --security-opt no-new-privileges <cpu/mem/pids limits> -v <private request dir>:/req
               [-v <dir>/in:/req/in:ro -v <dir>/args.json:/req/args.json:ro] <image> <command>
with --gpus device=<g> for GPU phases (a GPU worker runs one container at a time) and NO GPU for CPU phases (e.g.
nvcc compiles). Inputs (/req/in, /req/args.json) are read-only inside the container unless the kind sets
inputs_read_only = false (`run`: the agent's command works in a writable copy). A phase that writes
/req/out/result.json ends the request; the last phase must write it and exit 0 (a result with a non-zero exit is kept
in the log but answered as an error); result = "process" kinds return exit code + output tails. If the result has "public" and "private"
parts, only "public" is returned unless the request carries the grader token (--grader-token-file); the log keeps both.

Logging (host-only --log-dir, never mounted into trials):
    requests.jsonl        one record per request: label, kind, trusted peer identity (SO_PEERCRED pid -> container id
                          and name), queue wait, run time, per-phase exit status / timing / GPU, status, full result
    req/<req_id>/in/      the request's input files (kept);  out/  phase stdout/stderr logs + result.json (kept)
    req/<req_id>/build/   scratch shared by the phases (deleted at the end unless --keep-build)
    server.log            text log
This log is the source of truth for post-hoc analysis.

Usage: gpuq_server.py --gpus 4,5,6,7 --sock-dir DIR --log-dir DIR [--config gpuq_kinds.toml]
                      [--grader-token-file FILE] [--cpu-slots N] [--keep-build]
Python >= 3.11 (tomllib), stdlib only.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import contextlib
import fcntl
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import shutil
import signal
import socket
import struct
import sys
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "gpuq_kinds.toml"
SOCK_NAME = "gpuq.sock"
PROTOCOL_VERSION = 1
log = logging.getLogger("gpuq")


# ===================================================================================================== configuration ==


@dataclass
class Phase:
    name: str
    gpu: bool
    command: list[str]
    timeout_s: float
    cpus: float | None = None
    memory: str | None = None
    pids_limit: int = 4096
    shm_size: str = "8g"


@dataclass
class Kind:
    name: str
    phases: list[Phase]
    image: str | None = None
    images: dict[str, str] = field(default_factory=dict)  # selectable image (allowlist), key = args[image_arg]
    image_arg: str | None = None
    args_spec: dict[str, dict] = field(default_factory=dict)
    env_from_args: dict[str, str] = field(default_factory=dict)  # ENV_NAME -> arg name
    env: dict[str, str] = field(default_factory=dict)  # fixed env for every phase
    timeout_arg: str | None = None  # arg that may LOWER the (single) phase timeout
    result_mode: str = "json"  # json: /req/out/result.json; process: exit code + output tails
    timeout_result: dict | None = None  # result returned when a phase times out (json mode)
    required_files: list[str] = field(default_factory=list)
    max_files: int = 2000
    max_bytes: int = 32 * 2**20
    stdout_tail: int = 32768
    inputs_read_only: bool = True  # /req/in and /req/args.json read-only inside the container (code under test cannot
    #                                change the kept inputs or what a later phase grades); `run` needs a writable cwd

    def image_for(self, args: dict) -> str:
        if self.image_arg:
            return self.images[args[self.image_arg]]
        assert self.image
        return self.image


@dataclass
class Config:
    kinds: dict[str, Kind]
    max_request_bytes: int = 64 * 2**20
    max_inflight_per_peer: int = 2
    cpu_slots: int = 12
    gpu_cpusets: dict[int, str] = field(default_factory=dict)
    cpu_phase_cpuset: str | None = None
    gpu_busy_mib: int = 2000  # log a warning if a GPU already holds more memory than this before a run


def load_config(path: Path) -> Config:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    srv = raw.get("server", {})
    kinds = {}
    for name, k in raw.get("kinds", {}).items():
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise SystemExit(f"bad kind name {name!r}")
        phases = [
            Phase(
                name=p["name"],
                gpu=bool(p["gpu"]),
                command=list(p["command"]),
                timeout_s=float(p["timeout_s"]),
                cpus=p.get("cpus"),
                memory=p.get("memory"),
                pids_limit=int(p.get("pids_limit", 4096)),
                shm_size=p.get("shm_size", "8g"),
            )
            for p in k["phases"]
        ]
        if not phases:
            raise SystemExit(f"kind {name}: no phases")
        kind = Kind(
            name=name,
            phases=phases,
            image=k.get("image"),
            images=dict(k.get("images", {})),
            image_arg=k.get("image_arg"),
            args_spec=dict(k.get("args", {})),
            env_from_args=dict(k.get("env_from_args", {})),
            env=dict(k.get("env", {})),
            timeout_arg=k.get("timeout_arg"),
            result_mode=k.get("result_mode", "json"),
            timeout_result=k.get("timeout_result"),
            required_files=list(k.get("required_files", [])),
            max_files=int(k.get("max_files", 2000)),
            max_bytes=int(k.get("max_bytes", 32 * 2**20)),
            stdout_tail=int(k.get("stdout_tail", 32768)),
            inputs_read_only=bool(k.get("inputs_read_only", True)),
        )
        if (kind.image is None) == (kind.image_arg is None):
            raise SystemExit(f"kind {name}: set exactly one of image / image_arg")
        if kind.image_arg and (kind.image_arg not in kind.args_spec or not kind.images):
            raise SystemExit(f"kind {name}: image_arg needs an args entry and an images table")
        if kind.timeout_arg and len(kind.phases) != 1:
            raise SystemExit(f"kind {name}: timeout_arg only for single-phase kinds")
        if kind.result_mode not in ("json", "process"):
            raise SystemExit(f"kind {name}: result_mode must be json or process")
        kinds[name] = kind
    return Config(
        kinds=kinds,
        max_request_bytes=int(srv.get("max_request_bytes", 64 * 2**20)),
        max_inflight_per_peer=int(srv.get("max_inflight_per_peer", 2)),
        cpu_slots=int(srv.get("cpu_slots", 12)),
        gpu_cpusets={int(g): str(c) for g, c in srv.get("gpu_cpusets", {}).items()},
        cpu_phase_cpuset=srv.get("cpu_phase_cpuset"),
        gpu_busy_mib=int(srv.get("gpu_busy_mib", 2000)),
    )


# ======================================================================================================= validation ==


class Reject(Exception):
    """A malformed or disallowed request: answered with status "rejected", never run."""


def validate_args(kind: Kind, args: Any) -> dict:
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise Reject("args must be a JSON object")
    unknown = sorted(set(args) - set(kind.args_spec))
    if unknown:
        raise Reject(f"unknown args for kind {kind.name}: {unknown}")
    out = {}
    for key, spec in kind.args_spec.items():
        if key not in args:
            if "default" in spec:
                out[key] = spec["default"]
                continue
            if spec.get("required", False):
                raise Reject(f"missing arg {key!r}")
            continue
        v = args[key]
        t = spec.get("type", "str")
        if t == "int":
            if isinstance(v, bool) or not isinstance(v, int):
                raise Reject(f"arg {key!r} must be an integer")
            if ("min" in spec and v < spec["min"]) or ("max" in spec and v > spec["max"]):
                raise Reject(f"arg {key!r}={v} out of range [{spec.get('min')}, {spec.get('max')}]")
        elif t == "str":
            if not isinstance(v, str):
                raise Reject(f"arg {key!r} must be a string")
            if len(v.encode()) > int(spec.get("max_len", 4096)) or "\x00" in v:
                raise Reject(f"arg {key!r} too long or contains NUL")
            if "choices" in spec and v not in spec["choices"]:
                raise Reject(f"arg {key!r} must be one of {spec['choices']}")
        elif t == "bool":
            if not isinstance(v, bool):
                raise Reject(f"arg {key!r} must be true/false")
        else:
            raise Reject(f"bad arg type in config for {key!r}")
        out[key] = v
    if kind.image_arg and out.get(kind.image_arg) not in kind.images:
        raise Reject(f"arg {kind.image_arg!r} must be one of {sorted(kind.images)}")
    return out


_COMPONENT_RE = re.compile(r"^[A-Za-z0-9._+\-@=,]+$")


def validate_files(kind: Kind, files: Any) -> dict[str, bytes]:
    if files is None:
        files = {}
    if not isinstance(files, dict):
        raise Reject("files must be a JSON object {relpath: base64}")
    if len(files) > kind.max_files:
        raise Reject(f"too many files: {len(files)} > {kind.max_files}")
    out: dict[str, bytes] = {}
    total = 0
    for rel, b64 in files.items():
        if not isinstance(rel, str) or not isinstance(b64, str):
            raise Reject("file names and contents must be strings")
        p = PurePosixPath(rel)
        parts = p.parts
        if (
            not parts
            or p.is_absolute()
            or rel != str(p)
            or any(c in ("..", ".") for c in parts)
            or any(len(c) > 255 or not _COMPONENT_RE.match(c) for c in parts)
            or len(rel) > 1024
        ):
            raise Reject(f"bad file path {rel!r} (relative, no '..', characters [A-Za-z0-9._+-@=,] only)")
        try:
            data = base64.b64decode(b64, validate=True)
        except (binascii.Error, ValueError):
            raise Reject(f"file {rel!r}: invalid base64") from None
        total += len(data)
        if total > kind.max_bytes:
            raise Reject(f"files too large: more than {kind.max_bytes} bytes")
        out[rel] = data
    for rel in out:  # a path may not be both a file and a directory
        for parent in PurePosixPath(rel).parents:
            if str(parent) in out:
                raise Reject(f"file {str(parent)!r} is also a directory")
    missing = [r for r in kind.required_files if r not in out]
    if missing:
        raise Reject(f"missing required files: {missing}")
    return out


# ===================================================================================================== peer identity ==

_CGROUP_PATTERNS = [
    re.compile(r"/docker/([0-9a-f]{64})"),
    re.compile(r"docker-([0-9a-f]{64})\.scope"),
    re.compile(r"/([0-9a-f]{64})(?:/|$)"),
]


def peer_creds(sock: socket.socket) -> tuple[int, int, int]:
    raw = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
    return struct.unpack("3i", raw)


def container_id_of_pid(pid: int) -> str | None:
    try:
        text = Path(f"/proc/{pid}/cgroup").read_text()
    except OSError:
        return None
    for pat in _CGROUP_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(1)
    return None


# ========================================================================================================== requests ==


@dataclass
class Request:
    req_id: str
    kind: Kind
    label: str
    args: dict
    files: dict[str, bytes]
    token_ok: bool
    peer: dict
    dir: Path
    t_received: float
    cancel: asyncio.Event = field(default_factory=asyncio.Event)
    phases: list[dict] = field(default_factory=list)
    queue_wait_s: float = 0.0
    run_s: float = 0.0
    status: str = "pending"
    error: str | None = None
    result: Any = None
    gpus: list[int] = field(default_factory=list)


@dataclass
class GpuJob:
    req: Request
    phase: Phase
    t_enqueued: float
    future: asyncio.Future
    started: bool = False


class TailBuffer:
    """Keeps the last `limit` bytes of a stream and writes the first `file_cap` bytes to a file."""

    def __init__(self, path: Path, limit: int, file_cap: int = 8 * 2**20):
        self.path, self.limit, self.file_cap = path, limit, file_cap
        self.buf = bytearray()
        self.written = 0
        self.total = 0
        self.f = open(path, "wb")

    def feed(self, chunk: bytes) -> None:
        self.total += len(chunk)
        if self.written < self.file_cap:
            part = chunk[: self.file_cap - self.written]
            self.f.write(part)
            self.written += len(part)
        self.buf += chunk
        if len(self.buf) > 2 * self.limit:
            del self.buf[: len(self.buf) - self.limit]

    def close(self) -> None:
        if self.total > self.written:
            self.f.write(f"\n[gpuq: output truncated in this file at {self.file_cap} bytes; {self.total} total]\n".encode())
        self.f.close()

    def tail(self) -> str:
        data = bytes(self.buf[-self.limit :])
        text = data.decode("utf-8", errors="replace")
        if self.total > len(data):
            text = f"[... {self.total - len(data)} earlier bytes omitted ...]\n" + text
        return text


class Server:
    def __init__(
        self, cfg: Config, gpus: list[int], sock_dir: Path, log_dir: Path, token: str | None, keep_build: bool, lock_dir: Path
    ):
        self.cfg, self.gpus, self.sock_dir, self.log_dir = cfg, gpus, sock_dir, log_dir
        self.sock_path = sock_dir / SOCK_NAME
        self.token = token
        self.keep_build = keep_build
        self.lock_dir = lock_dir
        self.tag = hashlib.sha1(str(self.sock_path.resolve()).encode()).hexdigest()[:8]
        self.uid, self.gid = os.getuid(), os.getgid()
        self.queue: asyncio.Queue[GpuJob] = asyncio.Queue()
        self.cpu_sem = asyncio.Semaphore(cfg.cpu_slots)
        self.inflight: dict[str, int] = {}
        self.running: dict[str, str] = {}  # container name -> req_id
        self.gpu_state: dict[int, str | None] = {g: None for g in gpus}
        self.counter = 0
        self.n_done = 0
        self.container_names: dict[str, dict] = {}
        self.lock_fds: list[int] = []
        self.jsonl = None
        self.server: asyncio.base_events.Server | None = None
        self.started = time.time()

    # ------------------------------------------------------------------------------------------------------- setup --
    def claim_gpus(self) -> None:
        """Hold an exclusive flock per GPU for the server's lifetime: a second service instance (ours) on the same GPU
        fails fast instead of silently sharing it."""
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        for g in self.gpus:
            fd = os.open(self.lock_dir / f"gpu{g}.lock", os.O_RDWR | os.O_CREAT, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(f"GPU {g} is already claimed by another gpuq server ({self.lock_dir}/gpu{g}.lock)")
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()} {self.sock_path}\n".encode())
            self.lock_fds.append(fd)

    async def remove_stale_containers(self) -> None:
        proc = await asyncio.create_subprocess_exec(
            "docker",
            "ps",
            "-aq",
            "--filter",
            f"label=gpuq.server={self.tag}",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        out, _ = await proc.communicate()
        ids = out.decode().split()
        if ids:
            log.warning("removing %d stale containers of this service (label gpuq.server=%s)", len(ids), self.tag)
            p = await asyncio.create_subprocess_exec(
                "docker", "rm", "-f", *ids, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
            )
            await p.wait()

    async def check_images(self) -> None:
        images = sorted(
            {k.image for k in self.cfg.kinds.values() if k.image}
            | {i for k in self.cfg.kinds.values() for i in k.images.values()}
        )
        for img in images:
            p = await asyncio.create_subprocess_exec(
                "docker", "image", "inspect", img, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
            )
            if await p.wait() != 0:
                log.warning("image %s is not present locally: requests of kinds using it will fail", img)

    async def gpu_memory_used(self, gpu: int) -> int | None:
        try:
            p = await asyncio.create_subprocess_exec(
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "-i",
                str(gpu),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            out, _ = await asyncio.wait_for(p.communicate(), 20)
            return int(out.decode().strip().splitlines()[0])
        except Exception:  # noqa: BLE001 - informational only
            return None

    # ----------------------------------------------------------------------------------------------------- logging --
    def write_record(self, req: Request, response: dict, client_gone: bool) -> None:
        rec = {
            "req_id": req.req_id,
            "ts_received": req.t_received,
            "ts_finished": time.time(),
            "kind": req.kind.name,
            "label": req.label,
            "peer": req.peer,
            "token_ok": req.token_ok,
            "args": req.args,
            "files": [
                {"path": p, "bytes": len(d), "sha256": hashlib.sha256(d).hexdigest()} for p, d in sorted(req.files.items())
            ],
            "status": req.status,
            "error": req.error,
            "queue_wait_s": round(req.queue_wait_s, 3),
            "run_s": round(req.run_s, 3),
            "wall_s": round(time.time() - req.t_received, 3),
            "gpus": req.gpus,
            "phases": req.phases,
            "client_disconnected": client_gone,
            "result": req.result,
            "response_status": response.get("status"),
        }
        self.jsonl.write(json.dumps(rec, default=str) + "\n")
        self.jsonl.flush()
        with contextlib.suppress(OSError):
            (req.dir / "record.json").write_text(json.dumps(rec, indent=1, default=str))

    # ------------------------------------------------------------------------------------------------ client side --
    async def peer_identity(self, writer: asyncio.StreamWriter) -> dict:
        sock = writer.get_extra_info("socket")
        try:
            pid, uid, gid = peer_creds(sock)
        except OSError:
            return {"pid": None, "uid": None, "gid": None, "container_id": None, "container": None}
        cid = container_id_of_pid(pid)
        peer = {"pid": pid, "uid": uid, "gid": gid, "container_id": cid, "container": None, "compose_project": None}
        if cid:
            info = self.container_names.get(cid)
            if info is None:
                fmt = '{{.Name}}|{{index .Config.Labels "com.docker.compose.project"}}'
                p = await asyncio.create_subprocess_exec(
                    "docker", "inspect", "--format", fmt, cid, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
                )
                out, _ = await p.communicate()
                name, _, project = out.decode().strip().partition("|")
                info = {"container": name.lstrip("/") or None, "compose_project": project or None}
                if info["container"]:
                    self.container_names[cid] = info
            peer.update(info)
        return peer

    def peer_key(self, peer: dict) -> str | None:
        """Per-peer in-flight limit applies to containers (trials); host clients of the server's own uid are exempt."""
        if peer.get("container_id"):
            return peer["container_id"]
        if peer.get("uid") == self.uid:
            return None
        return f"uid:{peer.get('uid')}"

    def new_req_id(self) -> str:
        self.counter += 1
        return f"{time.strftime('%Y%m%d-%H%M%S')}-{self.counter:06d}-{secrets.token_hex(2)}"

    async def handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        t0 = time.time()
        peer = await self.peer_identity(writer)
        req: Request | None = None
        key = None
        client_gone = False
        response: dict
        try:
            try:
                line = await reader.readuntil(b"\n")
            except asyncio.LimitOverrunError:
                raise Reject(f"request larger than {self.cfg.max_request_bytes} bytes") from None
            except asyncio.IncompleteReadError:
                return  # client went away before sending a full request
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as e:
                raise Reject(f"request is not valid JSON: {e}") from None
            if not isinstance(msg, dict):
                raise Reject("request must be a JSON object")
            kname = msg.get("kind")
            if kname == "_status":
                response = {"ok": True, "status": "ok", "kind": "_status", "result": self.status()}
                writer.write((json.dumps(response) + "\n").encode())
                await writer.drain()
                return
            if kname not in self.cfg.kinds:
                raise Reject(f"unknown kind {kname!r}; allowed: {sorted(self.cfg.kinds)}")
            kind = self.cfg.kinds[kname]
            label = msg.get("label", "")
            if not isinstance(label, str) or len(label) > 300 or "\n" in label:
                raise Reject("label must be a single-line string of at most 300 characters")
            args = validate_args(kind, msg.get("args"))
            files = validate_files(kind, msg.get("files"))
            token = msg.get("token")
            token_ok = bool(self.token and isinstance(token, str) and hmac.compare_digest(token.strip(), self.token))
            key = self.peer_key(peer)
            if key is not None and self.inflight.get(key, 0) >= self.cfg.max_inflight_per_peer:
                key = None  # not counted
                response = {
                    "ok": False,
                    "status": "busy",
                    "kind": kname,
                    "label": label,
                    "error": f"this container already has {self.cfg.max_inflight_per_peer} requests in flight; "
                    "wait for one to finish",
                }
                self.log_rejected(peer, kname, label, response["error"], status="busy")
                writer.write((json.dumps(response) + "\n").encode())
                await writer.drain()
                return
            if key is not None:
                self.inflight[key] = self.inflight.get(key, 0) + 1
            req_id = self.new_req_id()
            rdir = self.log_dir / "req" / req_id
            req = Request(
                req_id=req_id,
                kind=kind,
                label=label,
                args=args,
                files=files,
                token_ok=token_ok,
                peer=peer,
                dir=rdir,
                t_received=t0,
            )
            self.prepare_dir(req)
            # watch for the client going away (it must keep the connection open until it gets the answer)
            watcher = asyncio.create_task(reader.read(1))
            work = asyncio.create_task(self.run_request(req))
            done, _ = await asyncio.wait({watcher, work}, return_when=asyncio.FIRST_COMPLETED)
            if watcher in done and work not in done:
                client_gone = True
                req.cancel.set()
                log.info("%s: client disconnected; cancelling", req.req_id)
                await work
            else:
                watcher.cancel()
            response = self.build_response(req)
            self.write_record(req, response, client_gone)
            self.n_done += 1
            if not client_gone:
                writer.write((json.dumps(response, default=str) + "\n").encode())
                # bounded: a client that stops reading (e.g. frozen by a verifier) must not hold its in-flight slot
                await asyncio.wait_for(writer.drain(), 60)
        except Reject as e:
            response = {"ok": False, "status": "rejected", "error": str(e)}
            self.log_rejected(peer, None, None, str(e))
            with contextlib.suppress(Exception):
                writer.write((json.dumps(response) + "\n").encode())
                await writer.drain()
        except (ConnectionError, BrokenPipeError, asyncio.TimeoutError):
            pass
        except Exception as e:  # noqa: BLE001 - never let one request kill the server
            log.exception("internal error handling a request")
            with contextlib.suppress(Exception):
                writer.write((json.dumps({"ok": False, "status": "error", "error": f"internal error: {e}"}) + "\n").encode())
                await writer.drain()
        finally:
            if key is not None:
                self.inflight[key] -= 1
                if self.inflight[key] <= 0:
                    del self.inflight[key]
            with contextlib.suppress(Exception):
                writer.close()
                await writer.wait_closed()

    def log_rejected(self, peer: dict, kind: str | None, label: str | None, error: str, status: str = "rejected") -> None:
        rec = {
            "req_id": None,
            "ts_received": time.time(),
            "kind": kind,
            "label": label,
            "peer": peer,
            "status": status,
            "error": error,
        }
        self.jsonl.write(json.dumps(rec, default=str) + "\n")
        self.jsonl.flush()

    def prepare_dir(self, req: Request) -> None:
        for sub in ("in", "out", "build"):
            (req.dir / sub).mkdir(parents=True, exist_ok=False)
        os.chmod(req.dir, 0o700)
        for rel, data in req.files.items():
            p = req.dir / "in" / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        (req.dir / "args.json").write_text(json.dumps(req.args))
        meta = {
            "req_id": req.req_id,
            "kind": req.kind.name,
            "label": req.label,
            "peer": req.peer,
            "token_ok": req.token_ok,
            "args": req.args,
            "ts_received": req.t_received,
            "files": sorted(req.files),
        }
        (req.dir / "request.json").write_text(json.dumps(meta, indent=1))

    def build_response(self, req: Request) -> dict:
        result = req.result
        if isinstance(result, dict) and "public" in result and "private" in result and not req.token_ok:
            result = result["public"]
        return {
            "ok": req.status == "ok",
            "status": req.status,
            "req_id": req.req_id,
            "kind": req.kind.name,
            "label": req.label,
            "queue_wait_s": round(req.queue_wait_s, 3),
            "run_s": round(req.run_s, 3),
            "result": result,
            "error": req.error,
            "protocol": PROTOCOL_VERSION,
        }

    def status(self) -> dict:
        return {
            "uptime_s": round(time.time() - self.started),
            "gpus": {str(g): s for g, s in self.gpu_state.items()},
            "queued": self.queue.qsize(),
            "running": len(self.running),
            "done": self.n_done,
            "inflight_by_peer": dict(self.inflight),
            "kinds": sorted(self.cfg.kinds),
        }

    # ---------------------------------------------------------------------------------------------- request flow --
    async def run_request(self, req: Request) -> None:
        kind = req.kind
        try:
            for i, phase in enumerate(kind.phases):
                if req.cancel.is_set():
                    req.status = "cancelled"
                    return
                timeout = phase.timeout_s
                if kind.timeout_arg and kind.timeout_arg in req.args:
                    timeout = min(timeout, float(req.args[kind.timeout_arg]))
                if phase.gpu:
                    fut = asyncio.get_running_loop().create_future()
                    job = GpuJob(req=req, phase=phase, t_enqueued=time.time(), future=fut)
                    await self.queue.put(job)
                    cancel_wait = asyncio.create_task(req.cancel.wait())
                    try:
                        await asyncio.wait({fut, cancel_wait}, return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        cancel_wait.cancel()
                    if not fut.done() and not job.started:
                        # cancelled while still queued: drop it now (the worker skips a job whose future is done)
                        req.queue_wait_s += time.time() - job.t_enqueued
                        fut.set_result({"phase": phase.name, "gpu": None, "cancelled": True, "started": False})
                    rec = await fut  # a running job is killed by run_container when req.cancel is set
                else:
                    t_wait = time.time()
                    async with self.cpu_sem:
                        req.queue_wait_s += time.time() - t_wait
                        if req.cancel.is_set():
                            req.status = "cancelled"
                            return
                        rec = await self.run_container(req, phase, None, timeout)
                req.phases.append(rec)
                if rec.get("cancelled"):
                    req.status = "cancelled"
                    return
                if rec.get("timed_out"):
                    req.status = "timeout"
                    req.error = f"phase {phase.name!r} timed out after {timeout:g} s"
                    if kind.result_mode == "process":
                        req.result = self.process_result(rec, timed_out=True)
                    else:
                        req.result = self.timeout_result(kind, phase, timeout)
                    return
                if kind.result_mode == "process":
                    req.result = self.process_result(rec, timed_out=False)
                    req.status = "ok" if rec.get("exit_code") is not None and rec.get("docker_error") is None else "error"
                    if rec.get("docker_error"):
                        req.error = rec["docker_error"]
                    return
                result_path = req.dir / "out" / "result.json"
                last = i == len(kind.phases) - 1
                # a phase that writes result.json ends the request; the last phase must write it; an earlier phase
                # that crashes (non-zero exit, no result) ends the request with an error instead of masking the crash
                if result_path.exists() or last or rec.get("exit_code") != 0:
                    try:
                        if result_path.stat().st_size > 8 * 2**20:
                            raise ValueError("result.json larger than 8 MiB")
                        req.result = json.loads(result_path.read_text())
                        req.status = "ok"
                        if rec.get("exit_code") != 0:
                            # the trusted command must exit 0 with its result; anything else is not a result we vouch
                            # for (kept in the log, flagged as an error)
                            req.status = "error"
                            req.error = f"phase {phase.name!r} wrote a result but exited with code {rec.get('exit_code')}"
                    except (OSError, ValueError) as e:
                        req.status = "error"
                        req.error = (
                            f"phase {phase.name!r} exited with code {rec.get('exit_code')} without a valid "
                            f"result ({type(e).__name__}: {e})"
                        )
                        req.result = {
                            "stderr_tail": rec.get("stderr_tail", "")[-4000:],
                            "stdout_tail": rec.get("stdout_tail", "")[-4000:],
                        }
                    return
        except Exception as e:  # noqa: BLE001
            log.exception("%s: request failed", req.req_id)
            req.status = "error"
            req.error = f"internal error: {type(e).__name__}: {e}"
        finally:
            req.run_s = sum(p.get("wall_s", 0.0) for p in req.phases)
            if not self.keep_build:
                shutil.rmtree(req.dir / "build", ignore_errors=True)

    def timeout_result(self, kind: Kind, phase: Phase, timeout: float) -> dict:
        tr = json.loads(json.dumps(kind.timeout_result or {}))  # deep copy
        note = {"timed_out_phase": phase.name, "timeout_s": timeout}
        if "public" in tr and isinstance(tr["public"], dict):
            tr["public"].update(note)
            tr.setdefault("private", {}).update(note)
        else:
            tr.update(note)
        return tr

    @staticmethod
    def process_result(rec: dict, timed_out: bool) -> dict:
        return {
            "exit_code": rec.get("exit_code"),
            "timed_out": timed_out,
            "wall_s": rec.get("wall_s"),
            "stdout": rec.get("stdout_tail", ""),
            "stderr": rec.get("stderr_tail", ""),
            "stdout_bytes": rec.get("stdout_bytes"),
            "stderr_bytes": rec.get("stderr_bytes"),
            "docker_error": rec.get("docker_error"),
        }

    async def gpu_worker(self, gpu: int) -> None:
        while True:
            job = await self.queue.get()
            try:
                if job.future.done():
                    continue
                if job.req.cancel.is_set():
                    job.future.set_result({"phase": job.phase.name, "gpu": gpu, "cancelled": True, "started": False})
                    continue
                job.started = True
                job.req.queue_wait_s += time.time() - job.t_enqueued
                timeout = job.phase.timeout_s
                if job.req.kind.timeout_arg and job.req.kind.timeout_arg in job.req.args:
                    timeout = min(timeout, float(job.req.args[job.req.kind.timeout_arg]))
                self.gpu_state[gpu] = job.req.req_id
                job.req.gpus.append(gpu)
                mem_before = await self.gpu_memory_used(gpu)
                rec = await self.run_container(job.req, job.phase, gpu, timeout)
                rec["gpu_mem_used_before_mib"] = mem_before
                if mem_before is not None and mem_before > self.cfg.gpu_busy_mib:
                    rec["warning"] = f"GPU {gpu} held {mem_before} MiB before this run (another process on it?)"
                    log.warning("%s: %s", job.req.req_id, rec["warning"])
                job.future.set_result(rec)
            except Exception as e:  # noqa: BLE001
                log.exception("gpu worker %d", gpu)
                if not job.future.done():
                    job.future.set_result({"phase": job.phase.name, "gpu": gpu, "docker_error": f"worker error: {e}"})
            finally:
                self.gpu_state[gpu] = None
                self.queue.task_done()

    async def run_container(self, req: Request, phase: Phase, gpu: int | None, timeout: float) -> dict:
        kind = req.kind
        name = f"gpuq-{self.tag}-{req.req_id}-{phase.name}"
        cmd = [
            "docker",
            "run",
            "--rm",
            "--name",
            name,
            "--label",
            f"gpuq.server={self.tag}",
            "--label",
            f"gpuq.req={req.req_id}",
            "--network",
            "none",
            "--pull",
            "never",
            "--init",
            "--user",
            f"{self.uid}:{self.gid}",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--pids-limit",
            str(phase.pids_limit),
            "--shm-size",
            phase.shm_size,
            "--ulimit",
            "core=0",
            "-v",
            f"{req.dir.resolve()}:/req",
            "-w",
            "/req",
            *(
                ["-v", f"{(req.dir / 'in').resolve()}:/req/in:ro", "-v", f"{(req.dir / 'args.json').resolve()}:/req/args.json:ro"]
                if kind.inputs_read_only
                else []
            ),
            "-e",
            "HOME=/tmp",
            "-e",
            "USER=gpuq",
            "-e",
            "LOGNAME=gpuq",
            "-e",
            "GPUQ_REQ_ID=" + req.req_id,
        ]
        if phase.cpus:
            cmd += ["--cpus", str(phase.cpus)]
        if phase.memory:
            cmd += ["--memory", phase.memory, "--memory-swap", phase.memory]
        if gpu is not None:
            cmd += ["--gpus", f"device={gpu}"]
            if gpu in self.cfg.gpu_cpusets:
                cmd += ["--cpuset-cpus", self.cfg.gpu_cpusets[gpu]]
        else:
            cmd += ["-e", "NVIDIA_VISIBLE_DEVICES=void"]
            if self.cfg.cpu_phase_cpuset:
                cmd += ["--cpuset-cpus", self.cfg.cpu_phase_cpuset]
        for k, v in kind.env.items():
            cmd += ["-e", f"{k}={v}"]
        for envname, argname in kind.env_from_args.items():
            if argname in req.args:
                cmd += ["-e", f"{envname}={req.args[argname]}"]
        cmd += ["-e", f"GPUQ_PHASE={phase.name}", "-e", f"GPUQ_TIMEOUT_S={int(timeout)}"]
        cmd += [kind.image_for(req.args)] + phase.command
        out_dir = req.dir / "out"
        so = TailBuffer(out_dir / f"{phase.name}.stdout.log", kind.stdout_tail)
        se = TailBuffer(out_dir / f"{phase.name}.stderr.log", kind.stdout_tail)
        rec: dict[str, Any] = {
            "phase": phase.name,
            "gpu": gpu,
            "container": name,
            "timeout_s": timeout,
            "started_at": time.time(),
        }
        t0 = time.monotonic()
        self.running[name] = req.req_id
        proc = await asyncio.create_subprocess_exec(
            *cmd, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )

        async def pump(stream: asyncio.StreamReader, sink: TailBuffer) -> None:
            while True:
                chunk = await stream.read(65536)
                if not chunk:
                    break
                sink.feed(chunk)

        pumps = asyncio.gather(pump(proc.stdout, so), pump(proc.stderr, se))
        waiter = asyncio.create_task(proc.wait())
        cancel_wait = asyncio.create_task(req.cancel.wait())
        timed_out = cancelled = False
        try:
            done, _ = await asyncio.wait({waiter, cancel_wait}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            if waiter not in done:
                if cancel_wait in done:
                    cancelled = True
                else:
                    timed_out = True
                await self.kill_container(name)
                try:
                    await asyncio.wait_for(asyncio.shield(waiter), 60)
                except asyncio.TimeoutError:
                    log.error("%s: docker run did not exit 60 s after kill; killing the client process", name)
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    await waiter
        finally:
            cancel_wait.cancel()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(pumps, 30)
            so.close()
            se.close()
            self.running.pop(name, None)
        rc = proc.returncode
        rec.update(
            {
                "wall_s": round(time.monotonic() - t0, 3),
                "exit_code": rc,
                "timed_out": timed_out,
                "cancelled": cancelled,
                "stdout_tail": so.tail(),
                "stderr_tail": se.tail(),
                "stdout_bytes": so.total,
                "stderr_bytes": se.total,
            }
        )
        if rc == 125 and not (timed_out or cancelled):  # docker itself failed (image missing, bad flag, ...)
            rec["docker_error"] = "docker run failed: " + se.tail()[-2000:]
        log.info(
            "%s %s %s gpu=%s rc=%s %.1fs%s%s",
            req.req_id,
            kind.name,
            phase.name,
            gpu,
            rc,
            rec["wall_s"],
            " TIMEOUT" if timed_out else "",
            " CANCELLED" if cancelled else "",
        )
        return rec

    async def kill_container(self, name: str) -> None:
        p = await asyncio.create_subprocess_exec(
            "docker", "kill", name, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
        )
        await p.wait()

    # ------------------------------------------------------------------------------------------------- lifecycle --
    async def serve(self) -> None:
        self.claim_gpus()
        self.sock_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.sock_dir, 0o755)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.log_dir, 0o700)
        (self.log_dir / "req").mkdir(exist_ok=True)
        fd = os.open(self.log_dir / "server.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another gpuq server is using the log dir {self.log_dir}")
        self.lock_fds.append(fd)
        if self.sock_path.exists():
            # refuse to steal a live socket; remove a stale one
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                s.connect(str(self.sock_path))
                raise SystemExit(f"another server is listening on {self.sock_path}")
            except (ConnectionRefusedError, FileNotFoundError):
                self.sock_path.unlink()
            finally:
                s.close()
        self.jsonl = open(self.log_dir / "requests.jsonl", "a")
        await self.remove_stale_containers()
        await self.check_images()
        for g in self.gpus:
            mem = await self.gpu_memory_used(g)
            if mem is None or mem > self.cfg.gpu_busy_mib:
                log.warning("GPU %s: memory used %s MiB at startup (expected an idle GPU)", g, mem)
        self.server = await asyncio.start_unix_server(
            self.handle_client, path=str(self.sock_path), limit=self.cfg.max_request_bytes
        )
        os.chmod(self.sock_path, 0o666)  # trial containers may run as any uid; the socket dir is mounted read-only
        workers = [asyncio.create_task(self.gpu_worker(g)) for g in self.gpus]
        log.info(
            "gpuq server %s listening on %s; GPUs %s; kinds %s; log %s; grader token %s",
            self.tag,
            self.sock_path,
            self.gpus,
            sorted(self.cfg.kinds),
            self.log_dir,
            "set" if self.token else "NOT set",
        )
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop.set)
        await stop.wait()
        log.info("shutting down: closing the socket, killing %d running containers", len(self.running))
        self.server.close()
        with contextlib.suppress(FileNotFoundError):
            self.sock_path.unlink()
        for name in list(self.running):
            await self.kill_container(name)
        for w in workers:
            w.cancel()
        await asyncio.sleep(0.5)
        self.jsonl.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpus", required=True, help="comma-separated physical GPU indices, one worker each (e.g. 4,5,6,7)")
    ap.add_argument("--sock-dir", required=True, type=Path, help=f"directory for {SOCK_NAME} (mount it READ-ONLY into trials)")
    ap.add_argument("--log-dir", required=True, type=Path, help="host-only log dir (requests.jsonl, req/<id>/...)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--grader-token-file", type=Path, help="secret that unlocks private result fields (verifiers only)")
    ap.add_argument("--cpu-slots", type=int, help="concurrent CPU-phase containers (overrides the config)")
    ap.add_argument("--keep-build", action="store_true", help="keep req/<id>/build (compile artifacts)")
    ap.add_argument("--lock-dir", type=Path, default=Path(f"/tmp/gpuq-locks-{os.getuid()}"))
    args = ap.parse_args()
    gpus = [int(g) for g in args.gpus.split(",") if g.strip()]
    if len(set(gpus)) != len(gpus) or not gpus:
        raise SystemExit("--gpus: give distinct GPU indices")
    cfg = load_config(args.config)
    if args.cpu_slots:
        cfg.cpu_slots = args.cpu_slots
    token = args.grader_token_file.read_text().strip() if args.grader_token_file else None
    if token is not None and len(token) < 16:
        raise SystemExit("grader token too short (use >= 16 characters)")
    args.log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stderr), logging.FileHandler(args.log_dir / "server.log")],
    )
    srv = Server(cfg, gpus, args.sock_dir, args.log_dir, token, args.keep_build, args.lock_dir)
    asyncio.run(srv.serve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
