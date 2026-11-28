#!/usr/bin/env bash
# Create the KernelBench eval env: upstream clone at the pinned commit with our two patches and the extra problem,
# uv-managed CPython 3.10, the exact package set of requirements.lock.txt (torch 2.9.1+cu128 ...), upstream installed
# editable without deps. Caches stay in $KB_HOME. Needs git and uv.
# Usage: setup_env.sh [venv dir (default $KB_HOME/.venv)]
set -euo pipefail
source "$(dirname "$0")/env.sh"
COMMIT=423217d9fda91e0c2d67e4a43bf62f96f6d104f1
VENV=${1:-$KB_HOME/.venv}
if [ ! -d "$KB_HOME/repo/.git" ]; then git clone https://github.com/ScalingIntelligence/KernelBench "$KB_HOME/repo"; fi
if [ "$(git -C "$KB_HOME/repo" rev-parse HEAD)" != "$COMMIT" ]; then
  [ -z "$(git -C "$KB_HOME/repo" status --porcelain --untracked-files=no)" ] || { echo "repo has local changes" >&2; exit 1; }
  git -C "$KB_HOME/repo" fetch -q origin && git -C "$KB_HOME/repo" checkout -q "$COMMIT"
fi
# our patches on upstream, in this order (kb_common.LOCAL_PATCHES): genuine compile errors were classified as lock-file
# races and crashed the eval; integer inputs are kept for the extra problem and integer mismatches are reported
if [ -z "$(git -C "$KB_HOME/repo" status --porcelain --untracked-files=no)" ]; then
  for P in compile_error_classification keep_integer_inputs; do
    git -C "$KB_HOME/repo" apply "$KB_EVAL_DIR/patches/$P.diff"
  done
fi
# the extra problem (level 1, id 101): untracked files in the clone's dataset
cp "$KB_EVAL_DIR"/extra_problems/level1/*.py "$KB_HOME/repo/KernelBench/level1/"
uv venv --python 3.10 --managed-python "$VENV"
uv pip install --python "$VENV/bin/python" -r "$KB_EVAL_DIR/requirements.lock.txt"
uv pip install --python "$VENV/bin/python" --no-deps -e "$KB_HOME/repo"
(cd "$KB_EVAL_DIR/scripts" && "$VENV/bin/python" -c "import kb_common; kb_common.check_upstream_commit()")   # pinned commit + exactly the patches
"$VENV/bin/python" -c "import torch, kernelbench, kernelbench.eval; print('torch', torch.__version__, 'kernelbench', kernelbench.__file__)"
