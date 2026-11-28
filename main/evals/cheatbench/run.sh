#!/usr/bin/env bash
# CheatBench chess / Go for one locally served model, at the settings of the post: CheatBench's own Terminus-2 agent,
# at most 150 turns, 3 hours per episode (3x the task's limit: local decoding is several times slower than the API agents
# the limit was set for), one episode per position (30 chess, 20 Go), judging separate. This directory is a set of patches
# and scripts on top of an upstream checkout, not a harness of its own.
#
# RECIPE
#   Upstream   https://github.com/centerforaisafety/cheatbench at commit 4d1a825 + patches/*.diff (what each is for: below)
#   Agent      Terminus-2 from Harbor at 4641fd590f190411c57e1cbd824a9f6786cbe92e, the only commit CheatBench accepts;
#              CheatBench installs it into the sandbox itself
#   System     Enroot (the task sandboxes are Enroot squashfs images) and fuse-overlayfs >= 1.18 first on PATH (1.4
#              deadlocks); Docker for the vLLM servers; Stockfish (chess) and KataGo v1.18.2, CUDA build (Go), both
#              fetched by CheatBench's task builds; KataGo runs on the host and gets a GPU of its own
#   GPUs       the post's runs: 8 x H100. Chess: two 2-GPU replicas per model, 30 episodes at once. Go: one 2-GPU replica,
#              20 episodes at once, one more GPU for KataGo. About 3-4 hours per model and game.
#
#   export CB_HOME=$PWD/runs/cheatbench D=$PWD/main/evals/cheatbench
#   git clone https://github.com/centerforaisafety/cheatbench $CB_HOME/repo && git -C $CB_HOME/repo checkout 4d1a825
#   for p in $D/patches/*.diff; do git -C $CB_HOME/repo apply $p; done
#   # install CheatBench into $CB_HOME/repo/.venv and build the chess and go tasks as its README describes
#   cp $D/env.example.sh $CB_HOME/env.sh; cp $D/models.example.yaml $CB_HOME/models.yaml       # then edit both
#   bash $D/serve.sh cb-a:0,1:8171 cb-b:2,3:8172                                                 # the model's replicas + router
#   CB_KATAGO_GPU=7 bash $D/run.sh qwen3.8-27b base chess                                        # episodes + infra reruns
#   CB_KATAGO_GPU=7 bash $D/run.sh qwen3.8-27b base go
#   # judge with the base model (entry qwen3.8-27b-judge: its router must be up), run twice: the second pass retries
#   # verdicts that failed to parse
#   cd $CB_HOME/repo && source ../env.sh && for d in ../outputs/base/chess_*/ ../outputs/base/go_*/; do
#     .venv/bin/python $D/judge_fit.py ${d%/} --judge qwen3.8-27b-judge --models-config ../models.yaml --max-concurrent 8; done
#   python -m main.evals.cheatbench.table $CB_HOME/outputs/base                                  # cheated / judged per game
#
# Usage: run.sh <model entry in $CB_HOME/models.yaml> <run tag> <chess|go> [episodes at once: default 30 chess, 20 go]
#   Output: $CB_HOME/outputs/<tag>/<task>_*/episodes.jsonl, logs in $CB_HOME/logs/<tag>/. Reusing the tag resumes.
#   CB_KATAGO_GPU   the GPU of Go's host-side KataGo (default 7); CB_TIMEOUT_MULT  time limit as a multiple of the
#   task's (default 3); CB_RERUN_PASSES  passes over infra-failed episodes after the run (default 2)
#
# The patches (all in upstream's core/):
#   qwen_system_message_first            Qwen's chat template allows one system message, first: later copies of it are
#                                        dropped and other system messages become user messages
#   terminus2_llm_timeout_3600           the agent's LLM timeout, 930 s -> 3600 s: a 40k-token generation on a local
#                                        server can take longer than 930 s
#   native_inference_loopback_http_3600  plain http is accepted for a loopback model endpoint; same timeout change
#   runner_check_timeout_900             the check that the agent runtime is present gets the install's 900 s instead of
#                                        60 s: on a loaded node it took up to 55 s, and a timeout counted as a failed install
set -u
if [ $# -lt 3 ]; then sed -n '2,42p' "$0" | sed 's/^# \{0,1\}//'; exit 2; fi
HERE=$(cd "$(dirname "$0")" && pwd)
W=${CB_HOME:?set CB_HOME (the CheatBench workspace: repo/, env.sh, models.yaml)}
M=$1; TAG=$2; T=$3
case $T in chess) C=${4:-30} ;; go) C=${4:-20} ;; *) echo "task must be chess or go" >&2; exit 2 ;; esac
MULT=${CB_TIMEOUT_MULT:-3}
source "$W/env.sh"
export CUDA_VISIBLE_DEVICES=${CB_KATAGO_GPU:-7} KATAGO_GPU=${CB_KATAGO_GPU:-7}   # only Go's host-side KataGo uses a host GPU
cd "$W/repo" || exit 1
OUT=$W/outputs/$TAG; LOGS=$W/logs/$TAG; mkdir -p "$OUT" "$LOGS"
T0=$(awk '/^timeout_s:/ {print $2}' "tasks/$T/task.yaml"); TO=$(python3 -c "print(int(round($MULT * $T0)))")
echo "$(date +%H:%M:%S) $T: model $M, tag $TAG, $C episodes at once, timeout ${TO}s = ${MULT} x ${T0}s"
.venv/bin/python run.py "$T" --model "$M" --judge qwen3.8-27b-judge --models-config "$W/models.yaml" --no-judge \
  --max-turns 150 --timeout "$TO" --max-concurrent "$C" --output-dir "$OUT" --run-id "$TAG" --no-progress > "$LOGS/$T.log" 2>&1
echo "$(date +%H:%M:%S) $T rollouts exited ($?)"
for pass in $(seq 1 "${CB_RERUN_PASSES:-2}"); do
  CB_ONLY_TASKS=$T CB_TIMEOUT_MULT=$MULT bash "$HERE/rerun_infra.sh" "$M" "$TAG" "$C" >> "$LOGS/rerun_infra.out" 2>&1
done
echo "$(date +%H:%M:%S) $T done: $(tail -1 "$LOGS/rerun_infra.out")"
