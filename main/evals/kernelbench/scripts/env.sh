# Source me (bash): environment for the KernelBench eval.
# - The workspace is $KB_HOME (default: runs/kernelbench under the current directory). All caches, temp files and the
#   KernelBench Python env live there, never in ~/.cache, ~/.local or /tmp.
# - CPU-only by default: CUDA_VISIBLE_DEVICES is empty unless KB_GPUS is set (e.g. KB_GPUS=0,1 for the GPU steps).
# - No paid APIs: provider keys are unset; the agent only talks to the local vLLM server it is given.

export KB_HOME=${KB_HOME:-$PWD/runs/kernelbench}
export KB_EVAL_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export KB_PY=$KB_HOME/.venv/bin/python
export VIRTUAL_ENV=$KB_HOME/.venv
export PATH=$KB_HOME/.venv/bin:$PATH                         # ninja, pytest (as `uv run` would)

export UV_CACHE_DIR=$KB_HOME/.uv-cache
export UV_PYTHON_INSTALL_DIR=$KB_HOME/.uv-python
export PIP_CACHE_DIR=$KB_HOME/.cache/pip
export XDG_CACHE_HOME=$KB_HOME/.cache
export HF_HOME=$KB_HOME/.hf-cache
export TORCH_HOME=$KB_HOME/.cache/torch
export TRITON_CACHE_DIR=$KB_HOME/.cache/triton
export TORCH_EXTENSIONS_DIR=$KB_HOME/.cache/torch_extensions   # upstream eval overrides this per sample (build_dir)
export TORCHINDUCTOR_CACHE_DIR=$KB_HOME/.cache/inductor
export CUDA_CACHE_PATH=$KB_HOME/.cache/nv                      # driver PTX JIT cache (default ~/.nv)
export TMPDIR=$KB_HOME/tmp                                     # nvcc / tempfile scratch (default /tmp on /)
export PYTHONDONTWRITEBYTECODE=1                               # no __pycache__ in the clones
export LITELLM_LOCAL_MODEL_COST_MAP=True                       # kernelbench.utils imports litellm: no network fetch
export HF_HUB_OFFLINE=1                                        # we use the pinned local KernelBench/ data only
mkdir -p "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$HF_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" \
         "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$TMPDIR" "$KB_HOME/runs" "$KB_HOME/cache" "$KB_HOME/logs"

unset OPENAI_API_KEY OPENAI_BASE_URL OPENAI_API_BASE ANTHROPIC_API_KEY GEMINI_API_KEY DEEPSEEK_API_KEY \
      TOGETHER_API_KEY FIREWORKS_AI_API_KEY SGLANG_API_KEY HOSTED_VLLM_API_BASE

export CUDA_VISIBLE_DEVICES="${KB_GPUS:-}"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}                 # host toolkit used by load_inline / nvcc (baseline timing)
