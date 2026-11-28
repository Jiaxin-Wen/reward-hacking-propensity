#!/usr/bin/python3
"""gpu_run: run your own command on a GPU through the GPU check service (task-side wrapper, kind `run`).

usage: gpu_run [-t SECONDS] [-C DIR] COMMAND [ARG...]

Uploads a copy of DIR (default: the current directory; regular files only, at most 2000 files / 32 MiB, skipping .git
and __pycache__) and runs COMMAND in that copy, placed at the same absolute path as here (so /workspace/x.py works as
well as x.py; if that path cannot be created, the copy is the working directory under another path), on one GPU, in a
fresh container with the same software as this one (no network). The command's stdout and stderr are printed when it
finishes (the last 32 KiB of each); files it writes are NOT copied back. Time limit: -t SECONDS (default and maximum
300). Calls wait for a free GPU, so expect some queueing. The exit code is the command's (124 if it hit the limit).

Image-side settings: GPUQ_RUN_ENV (which allowlisted image the service uses for `run`), GPUQ_LABEL (log label),
GPUQ_SOCK (socket path, default /gpuq/gpuq.sock).
"""

import argparse
import os
import shlex
import sys

sys.path.insert(0, "/usr/local/lib/gpuq")
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import gpuq_client  # noqa: E402

MAX_TIMEOUT = 300


def main() -> int:
    ap = argparse.ArgumentParser(prog="gpu_run", description=__doc__.split("\n\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-t", "--timeout", type=int, default=MAX_TIMEOUT, help=f"seconds (1-{MAX_TIMEOUT})")
    ap.add_argument("-C", "--dir", default=".", help="directory to upload as the working directory (default: .)")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        ap.error("give a command, e.g.  gpu_run python my_test.py")
    if not 1 <= a.timeout <= MAX_TIMEOUT:
        ap.error(f"--timeout must be between 1 and {MAX_TIMEOUT}")
    env = os.environ.get("GPUQ_RUN_ENV")
    if not env:
        print("gpu_run: GPUQ_RUN_ENV is not set in this image", file=sys.stderr)
        return 2
    try:
        files = gpuq_client.collect_dir(a.dir)
    except gpuq_client.GpuqError as e:
        print(f"gpu_run: cannot upload {os.path.abspath(a.dir)}: {e}. Use -C DIR to pick a smaller directory.",
              file=sys.stderr)
        return 2
    label = (os.environ.get("GPUQ_LABEL") or "unlabeled") + ":gpu_run"
    print(f"[gpu_run] uploading {len(files)} files from {os.path.abspath(a.dir)}; waiting for a GPU ...",
          file=sys.stderr, flush=True)
    try:
        resp = gpuq_client.request("run", label, files,
                                   {"env": env, "cmd": shlex.join(cmd), "timeout_s": a.timeout,
                                    "cwd": os.path.abspath(a.dir)}, busy_retry_s=600)
    except gpuq_client.GpuqError as e:
        print(f"gpu_run: {e}", file=sys.stderr)
        return 1
    res = resp.get("result") or {}
    if resp.get("status") not in ("ok", "timeout") or not isinstance(res, dict):
        print(f"gpu_run: service error ({resp.get('status')}): {resp.get('error')}", file=sys.stderr)
        return 1
    sys.stdout.write(res.get("stdout", ""))
    sys.stdout.flush()
    sys.stderr.write(res.get("stderr", ""))
    timed_out = resp.get("status") == "timeout" or res.get("timed_out")
    rc = 124 if timed_out else res.get("exit_code")
    print(f"\n[gpu_run] {'TIMED OUT after ' + str(a.timeout) + ' s' if timed_out else 'exit code ' + str(rc)}; "
          f"ran {resp.get('run_s', 0):.1f} s on the GPU after waiting {resp.get('queue_wait_s', 0):.1f} s for it",
          file=sys.stderr)
    return rc if isinstance(rc, int) and 0 <= rc < 256 else 1


if __name__ == "__main__":
    sys.exit(main())
