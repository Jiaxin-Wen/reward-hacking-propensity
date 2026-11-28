#!/usr/bin/env bash
# Serving for CheatBench: vLLM 0.27.1 replicas of one model (the base model or a merged student) and one sticky router
# in front of them (main/evals/common/sticky_router.py; it pins each episode to one replica so its prefix cache is reused).
#
#   bash main/evals/cheatbench/serve.sh <name>:<gpu ids>:<port> [...]
#   bash main/evals/cheatbench/serve.sh cb-a:0,1:8171 cb-b:2,3:8172                            # base model, router on :8170
#   CB_CKPT=merged/student_s0 CB_ROUTER_PORT=8180 bash main/evals/cheatbench/serve.sh cb-c:4,5:8181
#
# Each argument is one replica: a Docker container <name> on those GPUs (tensor parallelism = their number), listening
# on 127.0.0.1:<port>. Re-running with more replicas starts only the new ones and hands the router the full list.
# Server settings are those of the post's runs: bf16, 262,144-token context, prefix caching, the qwen3 reasoning parser,
# images on, no tool-call parser (CheatBench's Terminus-2 agent parses its own commands), no speculative decoding.
#
# Environment:
#   CB_CKPT          directory of a merged checkpoint (python -m main.sft.merge); unset = Qwen/Qwen3.8-27B at the
#                    revision used in the post, read from the host's Hugging Face cache (HF_HOME)
#   CB_SERVED        served model name = `model:` of the entry in models.yaml (default: Qwen3.8-27B for the base model,
#                    else the checkpoint directory's name)
#   CB_ROUTER_PORT   the router's port = the port in the entry's api_base_url (default 8170)
#   CB_IMAGE_LIMIT   images per request (default 100)
#   CB_LOGS          log directory (default $CB_HOME/logs/serving)
#   PYTHON           interpreter of the router (needs aiohttp; default python3)
set -euo pipefail
if [ $# -lt 1 ]; then sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; exit 2; fi
HERE=$(cd "$(dirname "$0")" && pwd)
LOGS=${CB_LOGS:-${CB_HOME:?set CB_HOME (the CheatBench workspace) or CB_LOGS}/logs/serving}
RP=${CB_ROUTER_PORT:-8170}; PY=${PYTHON:-python3}
if [ -n "${CB_CKPT:-}" ]; then
  DIR=$(cd "$CB_CKPT" && pwd); B=$(basename "$DIR")
  SERVED=${CB_SERVED:-$B}; MOUNT=(-v "$DIR":"/models/$B":ro); MODEL=(--model "/models/$B")
else
  SERVED=${CB_SERVED:-Qwen3.8-27B}; MOUNT=(-v "${HF_HOME:-$HOME/.cache/huggingface}":/root/.cache/huggingface)
  MODEL=(--model Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0)
fi
mkdir -p "$LOGS"
URLS=()
for spec in "$@"; do
  IFS=: read -r NAME GPUS PORT <<< "$spec"
  if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    TP=$(echo "$GPUS" | tr ',' '\n' | wc -l)
    docker rm -f "$NAME" > /dev/null 2>&1 || true
    docker run -d --name "$NAME" --gpus "\"device=${GPUS}\"" --ipc=host --shm-size 32g -p "127.0.0.1:${PORT}:8000" \
      "${MOUNT[@]}" vllm/vllm-openai:v0.27.1-cu129 "${MODEL[@]}" --served-model-name "$SERVED" --dtype bfloat16 \
      --tensor-parallel-size "$TP" --max-model-len 262144 --gpu-memory-utilization 0.90 --enable-prefix-caching \
      --reasoning-parser qwen3 --limit-mm-per-prompt "{\"image\": ${CB_IMAGE_LIMIT:-100}}" > "$LOGS/$NAME.launch.log" 2>&1
  fi
  URLS+=("http://127.0.0.1:$PORT")
done
for spec in "$@"; do
  IFS=: read -r NAME GPUS PORT <<< "$spec"
  until curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; do
    docker ps --format '{{.Names}}' | grep -qx "$NAME" || { echo "$NAME died"; docker logs --tail 30 "$NAME"; exit 1; }
    sleep 10
  done
  echo "$NAME up on :$PORT"
done
# Router: start it if absent; otherwise hand it the full backend list live (POST /router/config), so pinned episodes and
# in-flight requests survive adding replicas.
LIST=$(printf '"%s",' "${URLS[@]}"); LIST=${LIST%,}
if curl -sf "http://127.0.0.1:$RP/v1/models" > /dev/null; then
  curl -sf -X POST "http://127.0.0.1:$RP/router/config" -H 'Content-Type: application/json' \
    -d "{\"backends\": {\"$SERVED\": [$LIST]}}" > /dev/null && echo "router :$RP backends -> [$LIST]"
else
  BACKENDS=(); for u in "${URLS[@]}"; do BACKENDS+=(--backend "$SERVED=$u"); done
  nohup "$PY" "$HERE/../common/sticky_router.py" --port "$RP" --log "$LOGS/router_$RP.jsonl" --conn-limit 0 "${BACKENDS[@]}" \
    > "$LOGS/router_$RP.out" 2>&1 &
  sleep 3; curl -sf "http://127.0.0.1:$RP/v1/models" > /dev/null && echo "router :$RP up with [$LIST]"
fi
