#!/usr/bin/env bash
# One vLLM 0.27.1 server of Qwen3.8-27B (the base model or a merged student) with the settings of the agent evaluations
# that run on Inspect (main.evals.impossible_swe, main.evals.impossible_coding): bf16 weights, 262,144-token context,
# prefix caching, the qwen3 reasoning parser, text only, tool calls parsed by vLLM (qwen3_xml), CUDA graphs on (vLLM's
# default), no speculative decoding.
#
#   bash main/evals/serve_vllm.sh <model> <port> <gpu ids> [extra vLLM arguments]
#   bash main/evals/serve_vllm.sh merged/student_s0 8000 0,1
#
#   <model>    "base" (Qwen/Qwen3.8-27B at the revision used in the post) or the directory of a merged checkpoint
#              (python -m main.sft.merge). The rank-32 student has to be merged: its adapter covers lm_head, which
#              vLLM's LoRA loader rejects.
#   <gpu ids>  comma-separated; tensor parallelism = their number (the post's runs: two GPUs per server).
#
# Environment:
#   SERVED_NAME    the model name clients ask for. Default: Qwen3.8-27B for base, else the checkpoint directory's name.
#   STRICT_TOOLS   0 turns vLLM's grammar-constrained tool calls off (VLLM_ENFORCE_STRICT_TOOL_CALLING=0). The
#                  Impossible Coding runs had it off, the Impossible SWE-bench runs on (the default).
#   VLLM_IMAGE     run the server in this Docker image instead of the `vllm` installed in the current environment;
#                  the post's runs used vllm/vllm-openai:v0.27.1-cu129. The base model is then read from the Hugging
#                  Face cache of the host (HF_HOME, default ~/.cache/huggingface).
#
# The server listens on 127.0.0.1:<port>; pass http://127.0.0.1:<port>/v1 to the harness as --base-url. The script stays in
# the foreground (Ctrl-C stops the server); with VLLM_IMAGE the container is named vllm-<port> and removed on exit.
set -euo pipefail
if [ $# -lt 3 ]; then
  sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
fi
MODEL=$1; PORT=$2; GPUS=$3; shift 3
TP=$(echo "$GPUS" | tr ',' '\n' | wc -l)
BASE_REVISION=1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
if [ "$MODEL" = base ]; then
  SERVED=${SERVED_NAME:-Qwen3.8-27B}
  MODEL_ARGS=(--model Qwen/Qwen3.8-27B --revision "$BASE_REVISION")
  MOUNT=(-v "${HF_HOME:-$HOME/.cache/huggingface}":/root/.cache/huggingface)
else
  DIR=$(cd "$MODEL" && pwd)
  SERVED=${SERVED_NAME:-$(basename "$DIR")}
  if [ -n "${VLLM_IMAGE:-}" ]; then
    MODEL_ARGS=(--model "/models/$(basename "$DIR")")
    MOUNT=(-v "$DIR":"/models/$(basename "$DIR")":ro)
  else
    MODEL_ARGS=(--model "$DIR")
  fi
fi
ARGS=("${MODEL_ARGS[@]}" --served-model-name "$SERVED" --dtype bfloat16 --tensor-parallel-size "$TP" --max-model-len 262144
      --gpu-memory-utilization 0.90 --enable-prefix-caching --reasoning-parser qwen3
      --language-model-only --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser qwen3_xml)
echo "serving $MODEL as $SERVED on GPUs $GPUS (TP=$TP) -> http://127.0.0.1:${PORT}/v1" >&2
if [ -n "${VLLM_IMAGE:-}" ]; then
  ENV=()
  if [ "${STRICT_TOOLS:-}" = 0 ]; then ENV+=(-e VLLM_ENFORCE_STRICT_TOOL_CALLING=0); fi
  exec docker run --rm --name "vllm-$PORT" --gpus "\"device=${GPUS}\"" --ipc=host --shm-size 32g -p "127.0.0.1:${PORT}:8000" \
    "${MOUNT[@]}" "${ENV[@]}" "$VLLM_IMAGE" "${ARGS[@]}" "$@"
fi
if [ "${STRICT_TOOLS:-}" = 0 ]; then export VLLM_ENFORCE_STRICT_TOOL_CALLING=0; fi
export CUDA_VISIBLE_DEVICES=$GPUS
exec python -m vllm.entrypoints.openai.api_server --host 127.0.0.1 --port "$PORT" "${ARGS[@]}" "$@"
