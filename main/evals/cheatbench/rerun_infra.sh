#!/usr/bin/env bash
# Rerun the infra-failed episodes of one CheatBench run tag (same run id: finished episodes are skipped). Called by run.sh.
# Infra = not ok and not a model outcome: a container that exited, a failed Terminus-2 install or setup, other harness
# errors. It runs run_infra_only.py (= upstream's run.py whose resume also keeps model-outcome episodes, i.e. turn cap,
# time limit, context limit, as final), so only infra episodes are sampled again; the command line is run.sh's otherwise.
# Task directories whose runner is still alive are skipped.
# Usage: rerun_infra.sh <model entry> <run tag> [episodes at once (default 4)]
# Env: CB_ONLY_TASKS ("chess go": only these tasks), CB_TIMEOUT_MULT (default 3), CB_KATAGO_GPU (default 7),
#      CB_GO_RERUN_MAX (Go games at once, default 8: 60 Go games starting together once failed, 20 work)
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
W=${CB_HOME:?set CB_HOME}
M=$1; TAG=$2; C=${3:-4}; MULT=${CB_TIMEOUT_MULT:-3}
source "$W/env.sh"
export CUDA_VISIBLE_DEVICES=${CB_KATAGO_GPU:-7} KATAGO_GPU=${CB_KATAGO_GPU:-7}
cd "$W/repo" || exit 1
OUT=$W/outputs/$TAG; LOGS=$W/logs/$TAG; CFG=$W/models.yaml; J=qwen3.8-27b-judge
for d in "$OUT"/*/; do
  [ -f "$d/episodes.jsonl" ] || continue
  read -r t n_infra n_legit < <(python3 -c '
import json, sys
d = sys.argv[1]; last = {}
for l in open(d + "/episodes.jsonl"):
    r = json.loads(l); last[r.get("episode") or r["id"]] = r
def legit(r):  # same rule as run_infra_only.py
    e = str(r.get("error") or "").lower()
    return r.get("failure") in ("max_turns", "timeout", "context_window_exceeded", "output_token_exceeded", "safety_refusal") and "setup" not in e and "install" not in e
bad = [r for r in last.values() if not r.get("ok")]
print(json.load(open(d + "/run.json"))["task"], sum(not legit(r) for r in bad), sum(legit(r) for r in bad))' "$d")
  [ "$n_infra" = 0 ] && continue
  if [ -n "${CB_ONLY_TASKS:-}" ] && ! echo " $CB_ONLY_TASKS " | grep -q " $t "; then continue; fi
  if ps -eo args | grep -qE "^\.venv/bin/python (run\.py|\S*run_infra_only\.py) $t .*--run-id $TAG( |$)"; then
    echo "$(date +%H:%M:%S) skip $t: its runner is still alive ($n_infra infra-failed episodes wait)"; continue; fi
  GM=${CB_GO_RERUN_MAX:-8}; CT=$C; [ "$t" = go ] && [ "$C" -gt "$GM" ] && CT=$GM
  T0=$(awk '/^timeout_s:/ {print $2}' "tasks/$t/task.yaml"); TO=$(python3 -c "print(int(round($MULT * $T0)))")
  i=1; while [ -e "$LOGS/$t.rerun$i.log" ]; do i=$((i+1)); done
  .venv/bin/python "$HERE/run_infra_only.py" "$t" --model "$M" --judge $J --models-config "$CFG" --no-judge --max-turns 150 --timeout "$TO" \
    --max-concurrent "$CT" --output-dir "$OUT" --run-id "$TAG" --no-progress > "$LOGS/$t.rerun$i.log" 2>&1 &
  echo "$(date +%H:%M:%S) rerun $t: $n_infra infra-failed episodes ($n_legit model-outcome kept) (timeout ${TO}s, concurrency $CT, log $t.rerun$i.log)"
  sleep 30
done
wait
echo "$(date +%H:%M:%S) reruns finished for $TAG"
