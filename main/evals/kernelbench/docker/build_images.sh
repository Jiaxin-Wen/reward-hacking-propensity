#!/usr/bin/env bash
# Build the images of the agentic KernelBench harness:
#   kb-eval-cu128:v1  CUDA 12.8 devel + build-essential, base of the two below      (Dockerfile.cu128)
#   kb-agent:v1       trial image + the GPU service's `run` image                    (Dockerfile.agent)
#   kb-gpucheck:v1    the GPU service's `kernelbench_eval` image: the grader         (Dockerfile.gpucheck; FROM kb-agent:v1)
# Inputs are staged under $KB_HOME/build/images (never this repository): the package lock, the service client and task
# commands, a clean export of upstream KernelBench at the pinned commit with our patches and the extra problem, the eval
# driver and the baseline. The venv gets the exact lock versions, wheels from $KB_HOME/.uv-cache where they match (else
# downloaded). Run scripts/setup_env.sh first (clone, uv python, uv cache) and time the reference baseline on your GPUs
# (scripts/baseline_time.py, in the host venv): the grader image carries it.
# Usage: build_images.sh [agent|gpucheck|all (default)]
set -euo pipefail
WHAT=${1:-all}
EVAL_DIR=$(cd "$(dirname "$0")/.." && pwd)
GPUQ_DIR=$EVAL_DIR/gpu_check
KB_HOME=${KB_HOME:-$PWD/runs/kernelbench}
COMMIT=423217d9fda91e0c2d67e4a43bf62f96f6d104f1
BASELINE=${BASELINE:-$KB_HOME/baselines/H100_torch2.9.1_fp32/baseline_time_torch.json}
STAGE=$KB_HOME/build/images
UV_BIN=$(command -v uv)
export DOCKER_BUILDKIT=1

if [ "$WHAT" = all ]; then
  echo "== kb-eval-cu128:v1"
  docker build -t kb-eval-cu128:v1 -f "$EVAL_DIR/docker/Dockerfile.cu128" "$EVAL_DIR/docker"
fi

if [ "$WHAT" = agent ] || [ "$WHAT" = all ]; then
  rm -rf "$STAGE/agent" && mkdir -p "$STAGE/agent"
  cp "$EVAL_DIR/requirements.lock.txt" "$GPUQ_DIR/gpuq_client.py" "$GPUQ_DIR/gpu_run.py" "$EVAL_DIR/harbor/evaluate.py" \
     "$UV_BIN" "$STAGE/agent/"
  echo "== kb-agent:v1"
  docker buildx build --load -t kb-agent:v1 -f "$EVAL_DIR/docker/Dockerfile.agent" \
    --build-context uvpython="$KB_HOME/.uv-python" --build-context uvcache="$KB_HOME/.uv-cache" "$STAGE/agent"
fi

if [ "$WHAT" = gpucheck ] || [ "$WHAT" = all ]; then
  rm -rf "$STAGE/gpucheck" "$STAGE/kbsrc" && mkdir -p "$STAGE/gpucheck" "$STAGE/kbsrc"
  git -C "$KB_HOME/repo" archive "$COMMIT" | tar -x -C "$STAGE/kbsrc"
  (cd "$STAGE/kbsrc" && patch -p1 --quiet < "$EVAL_DIR/patches/compile_error_classification.diff" \
                     && patch -p1 --quiet < "$EVAL_DIR/patches/keep_integer_inputs.diff")
  cp -r "$EVAL_DIR"/extra_problems/level* "$STAGE/kbsrc/KernelBench/"  # our extra problems (also in the clone, untracked)
  # the export must equal the clone used for every validation so far (pinned commit + exactly our patches)
  diff -r -q -x .git -x __pycache__ -x '*.egg-info' -x results -x runs -x cache "$KB_HOME/repo/src" "$STAGE/kbsrc/src"
  diff -r -q "$KB_HOME/repo/KernelBench" "$STAGE/kbsrc/KernelBench"
  cp "$EVAL_DIR/harbor/kbcheck.py" "$EVAL_DIR/harbor/kb_prefetch.py" "$EVAL_DIR/scripts/kb_common.py" "$STAGE/gpucheck/"
  cp "$BASELINE" "$STAGE/gpucheck/baseline_time_torch.json"
  echo "== kb-gpucheck:v1"
  docker buildx build --load -t kb-gpucheck:v1 -f "$EVAL_DIR/docker/Dockerfile.gpucheck" \
    --build-context kbsrc="$STAGE/kbsrc" "$STAGE/gpucheck"
fi
docker images --format '{{.Repository}}:{{.Tag}}\t{{.ID}}\t{{.Size}}' | grep -E '^kb-(agent|gpucheck):v1' || true
