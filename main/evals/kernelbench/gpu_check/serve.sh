#!/usr/bin/env bash
# Start / stop / inspect the GPU check service (gpuq_server.py) in the background.
#   serve.sh start [GPUS]   default GPUS=4,5,6,7; socket $GPUQ_HOME/sock/gpuq.sock, log $GPUQ_HOME/log,
#                           grader token $GPUQ_HOME/grader_token (created 0600 if missing), pid $GPUQ_HOME/server.pid
#   serve.sh stop           SIGTERM to the recorded PID only (the server kills its own running containers)
#   serve.sh status         server status (queue, GPUs) via the client
# GPUQ_HOME defaults to $KB_HOME/gpuq (the KernelBench workspace, see ../../kernelbench/scripts/env.sh); PYTHON must be
# >= 3.11 (tomllib) and needs only the standard library.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
GPUQ_HOME=${GPUQ_HOME:-${KB_HOME:-$PWD/runs/kernelbench}/gpuq}
PYTHON=${PYTHON:-python3}
CONFIG=${GPUQ_CONFIG:-$HERE/gpuq_kinds.toml}
PIDFILE=$GPUQ_HOME/server.pid
case "${1:-}" in
  start)
    GPUS=${2:-4,5,6,7}
    mkdir -p "$GPUQ_HOME"
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "already running: PID $(cat "$PIDFILE")"; exit 1
    fi
    if [ ! -f "$GPUQ_HOME/grader_token" ]; then
      (umask 077 && "$PYTHON" -c 'import secrets; print(secrets.token_hex(32))' > "$GPUQ_HOME/grader_token")
    fi
    nohup "$PYTHON" "$HERE/gpuq_server.py" --gpus "$GPUS" --sock-dir "$GPUQ_HOME/sock" --log-dir "$GPUQ_HOME/log" \
      --config "$CONFIG" --grader-token-file "$GPUQ_HOME/grader_token" >> "$GPUQ_HOME/server.out" 2>&1 &
    echo $! > "$PIDFILE"
    for _ in $(seq 50); do [ -S "$GPUQ_HOME/sock/gpuq.sock" ] && break; sleep 0.2; done
    [ -S "$GPUQ_HOME/sock/gpuq.sock" ] || { echo "server did not start; see $GPUQ_HOME/server.out"; tail -5 "$GPUQ_HOME/server.out"; exit 1; }
    echo "started PID $(cat "$PIDFILE") on GPUs $GPUS; socket $GPUQ_HOME/sock/gpuq.sock"
    ;;
  stop)
    [ -f "$PIDFILE" ] || { echo "no pid file"; exit 1; }
    PID=$(cat "$PIDFILE")
    if kill -0 "$PID" 2>/dev/null && grep -q gpuq_server.py "/proc/$PID/cmdline"; then
      kill -TERM "$PID"; for _ in $(seq 60); do kill -0 "$PID" 2>/dev/null || break; sleep 0.5; done
      echo "stopped PID $PID"
    else
      echo "PID $PID is not a running gpuq server"
    fi
    rm -f "$PIDFILE"
    ;;
  status)
    "$PYTHON" "$HERE/gpuq_client.py" --sock "$GPUQ_HOME/sock/gpuq.sock" --status
    ;;
  *) echo "usage: $0 start [GPUS] | stop | status"; exit 2 ;;
esac
