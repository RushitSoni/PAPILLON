#!/bin/bash
# Actor-critic PAPILLON, run the same way as the successful runs:
#   server : serve_hf.py on a GPU node, started with sbatch. GPU=rtx (DEFAULT in this bundle: rtx6000-fullgpu, gpu:rtx_pro:1, serve_hf_rtx.sbatch = the original setup of job 1010)
#            or GPU=h200 (h200-fullgpu, gpu:h200:1, serve_hf_h200.sbatch) as a fallback
#   eval   : eval_actor_critic.py on the master node, talking straight to the GPU node (no tunnel)  (like run_eval.sh)
# No time limit: nothing stops the run automatically. It ends when the eval finishes (the GPU job is then cancelled), or when you stop it by hand
#   (pkill -f run_all.sh, which also cancels the GPU job). Everything is resumable:
#   rows are checkpointed one by one in results/actor_critic/rows*.jsonl, so running the SAME command again continues.
# The 237 rows are split over SHARDS parallel workers (default 2) that share the one server, like your earlier parallel runs;
# when they finish, one final pass writes summary.json / per_example.csv / loop_details.csv.
#
#   bash run_all.sh --check        # setup check only, submits nothing
#   LIMIT=5 bash run_all.sh        # smoke test (5 rows, writes results_smoke/)
#   bash launch.sh                 # full run in the background (survives logout)   <- normal use
# Env (all optional): GPU=rtx|h200  SHARDS=2  MAX_LOOPS=5  LIMIT=0  OUT_DIR  MODEL_PATH  BASE_NAME  PORT  VENV
cd "$(dirname "$0")" || exit 1
HERE=$PWD
ts() { date '+%F %T'; }
log() { echo "[$(ts)] $*"; }

CHECK=0
for a in "$@"; do case "$a" in --check) CHECK=1 ;; *) echo "unknown argument: $a (only --check is accepted)"; exit 2 ;; esac; done
SYSTEM=actor_critic
GPU=${GPU:-rtx}
case "$GPU" in
  h200) SBATCH_FILE=serve_hf_h200.sbatch; PARTITION=h200-fullgpu ;;
  rtx)  SBATCH_FILE=serve_hf_rtx.sbatch;  PARTITION=rtx6000-fullgpu ;;
  *) echo "unknown GPU=$GPU (use h200 or rtx)"; exit 2 ;;
esac
QUEUE_WAIT_MIN=${QUEUE_WAIT_MIN:-180}      # max wait for the GPU job to start
READY_WAIT_MIN=${READY_WAIT_MIN:-30}       # max wait for the model to load
MODEL_PATH=${MODEL_PATH:-$HOME/papillon/models/Llama-3.1-8B-Instruct}
BASE_NAME=${BASE_NAME:-llama31-8b-base}
PORT=${PORT:-8000}
LIMIT=${LIMIT:-0}
SHARDS=${SHARDS:-2}
MAX_LOOPS=${MAX_LOOPS:-5}
OUT_DIR=${OUT_DIR:-results}; [ "$LIMIT" != "0" ] && [ "$OUT_DIR" = "results" ] && OUT_DIR=results_smoke
DATA=papillon_repo/pupa/PUPA_TNB.csv
[ "$LIMIT" != "0" ] && [ "$LIMIT" -lt "$SHARDS" ] 2>/dev/null && SHARDS=1

# venv: reuse the one from the successful runs (python3.9 + dspy 2.5.35), else create it
if [ -z "$VENV" ]; then
  for c in "$HOME/papillon_project/.venv-eval" "$HERE/.venv-eval"; do [ -x "$c/bin/python" ] && VENV=$c && break; done
  VENV=${VENV:-$HERE/.venv-eval}
fi
PY=$VENV/bin/python

problems=0
bad() { log "PROBLEM: $*"; problems=$((problems + 1)); }
if [ -f "$MODEL_PATH/config.json" ]; then
  nshard=$(ls "$MODEL_PATH"/*.safetensors 2>/dev/null | wc -l); gb=$(du -cb "$MODEL_PATH"/*.safetensors 2>/dev/null | tail -1 | awk '{printf "%d", $1/1e9}')
  { [ "$nshard" -ge 1 ] && [ "${gb:-0}" -ge 15 ]; } || bad "model weights look incomplete in $MODEL_PATH ($nshard safetensors files, ${gb:-0} GB; Llama-3.1-8B bf16 is about 16 GB)"
  [ -f "$MODEL_PATH/tokenizer.json" ] || bad "tokenizer.json missing in $MODEL_PATH"
  case "$MODEL_PATH" in *merged*|*sft*) bad "MODEL_PATH must be the BASE model, not a fine-tuned/merged folder";; esac
else bad "model not found at $MODEL_PATH (set MODEL_PATH)"; fi
[ -f "$DATA" ] || bad "missing $DATA"
[ -n "$OPENAI_API_KEY" ] || bad "OPENAI_API_KEY is not set (export your AICredits key in this shell)"
command -v sbatch >/dev/null && command -v squeue >/dev/null || bad "sbatch/squeue not found (run this on the cluster master node)"
if [ ! -x "$PY" ]; then
  if [ "$CHECK" = 1 ]; then bad "venv $VENV does not exist (run_all.sh will create it)";
  else
    log "creating venv $VENV (dspy 2.5.35 order from requirements.txt)"
    python3 -m venv "$VENV" && "$PY" -m pip install -q --no-deps dspy==2.5.35 && "$PY" -m pip install -q -r requirements.txt || bad "venv creation failed"
  fi
fi
[ -x "$PY" ] && { "$PY" -c "import dspy, litellm, pandas, numpy, requests, tqdm" 2>/dev/null || bad "venv $VENV is missing packages (pip install --no-deps dspy==2.5.35; pip install -r requirements.txt)"; }
[ -f results/paper_opt/per_example.csv ] || log "note: results/paper_opt/per_example.csv missing -> the final comparison needs it"
[ -f "$SBATCH_FILE" ] || bad "missing $SBATCH_FILE"
command -v sinfo >/dev/null && sinfo -h -p "$PARTITION" -o "%P %a %D %t" | sed 's/^/[sinfo] /'
if [ "$problems" -gt 0 ]; then log "$problems problem(s) found - fix them and run again"; exit 1; fi
log "setup OK: gpu=$GPU ($PARTITION) venv=$VENV model=$MODEL_PATH shards=$SHARDS max_loops=$MAX_LOOPS out=$OUT_DIR"
[ "$CHECK" = 1 ] && exit 0

# only one instance at a time
exec 9>"$HERE/.run_all.lock"; flock -n 9 || { log "another run_all.sh is already running here"; exit 1; }

SERVER_JOB_FILE=$HERE/.server_job
SERVER_JOB=""; PIDS=()
cleanup() {
  trap - EXIT INT TERM
  for p in "${PIDS[@]}"; do kill -TERM "$p" 2>/dev/null; done
  [ ${#PIDS[@]} -gt 0 ] && sleep 3
  if [ -n "$SERVER_JOB" ]; then log "cancelling server job $SERVER_JOB"; scancel "$SERVER_JOB" 2>/dev/null; rm -f "$SERVER_JOB_FILE"; fi
}
trap cleanup EXIT
trap 'log "signal received, stopping (progress is saved)"; exit 143' INT TERM

job_state() { squeue -h -j "$1" -o %T 2>/dev/null | head -1; }

# ---- 1. server: reuse our own still-alive job, otherwise submit a new one --------------------------------------
if [ -f "$SERVER_JOB_FILE" ] && [ -n "$(job_state "$(cat "$SERVER_JOB_FILE")")" ]; then
  SERVER_JOB=$(cat "$SERVER_JOB_FILE"); log "re-using running server job $SERVER_JOB"
else
  SERVER_JOB=$(sbatch --parsable --export=ALL,MODEL_PATH="$MODEL_PATH",BASE_NAME="$BASE_NAME" "$SBATCH_FILE") || { log "sbatch failed"; SERVER_JOB=""; exit 1; }
  SERVER_JOB=${SERVER_JOB%%;*}; echo "$SERVER_JOB" > "$SERVER_JOB_FILE"
  log "submitted server job $SERVER_JOB ($PARTITION, no --time limit set)"
fi
t0=$(date +%s)
while [ "$(job_state "$SERVER_JOB")" != "RUNNING" ]; do
  [ -z "$(job_state "$SERVER_JOB")" ] && { log "server job $SERVER_JOB ended before running"; tail -5 "serve-$SERVER_JOB.err" 2>/dev/null; exit 1; }
  [ $(( $(date +%s) - t0 )) -gt $((QUEUE_WAIT_MIN * 60)) ] && { log "GPU job still queued after ${QUEUE_WAIT_MIN} min - giving up (progress saved)"; exit 1; }
  sleep 15
done
NODE=$(squeue -h -j "$SERVER_JOB" -o %N); log "server running on $NODE; waiting for the model to load"
t0=$(date +%s)
until grep -q "READY: serving" "serve-$SERVER_JOB.out" 2>/dev/null; do
  [ -z "$(job_state "$SERVER_JOB")" ] && { log "server job died while loading"; tail -15 "serve-$SERVER_JOB.err" 2>/dev/null; exit 1; }
  [ $(( $(date +%s) - t0 )) -gt $((READY_WAIT_MIN * 60)) ] && { log "model not ready after ${READY_WAIT_MIN} min"; tail -15 "serve-$SERVER_JOB.err" 2>/dev/null; exit 1; }
  sleep 10
done
for i in 1 2 3 4 5 6 7 8 9; do
  curl -s -m 10 "http://$NODE:$PORT/v1/models" | grep -q "\"$BASE_NAME\"" && break
  [ "$i" = 9 ] && { log "cannot reach http://$NODE:$PORT/v1/models from here"; exit 1; }
  sleep 10
done
log "server ready: http://$NODE:$PORT  model=$BASE_NAME (actor and critic)"

# ---- 2. evaluation: SHARDS parallel workers, then one final pass, no time limit -------------------
export PYTHONUTF8=1 PYTHONUNBUFFERED=1
EXTRA=(); [ "$LIMIT" != "0" ] && EXTRA+=(--limit "$LIMIT")
log "eval started: no automatic stop; cancel it yourself when done (pkill -f run_all.sh)"
start_eval() {   # $1 = shard index (or "final"), sets LAST_PID (a function, not $(...), so that `wait` works)
  local k=$1 sh=() lg="eval_${SYSTEM}.log"
  if [ "$k" != final ]; then sh=(--shard "$k" --num_shards "$SHARDS"); lg="eval_${SYSTEM}_s$k.log"; fi
  "$PY" eval_actor_critic.py --repo papillon_repo --data_file "$DATA" \
    --openai_model openai/gpt-4o-mini --api_base "${API_BASE:-https://aicredits.in/v1}" --out_dir "$OUT_DIR" \
    --local_host "$NODE" --local_port "$PORT" --local_model_name "$BASE_NAME" \
    --prompt_file ORIGINAL_LLAMA31_8B --max_loops "$MAX_LOOPS" --system_name "$SYSTEM" "${sh[@]}" "${EXTRA[@]}" >> "$lg" 2>&1 &
  LAST_PID=$!
}
STATUS=ok
if [ "$SHARDS" -gt 1 ]; then
  declare -A PID; declare -A RC
  for k in $(seq 0 $((SHARDS - 1))); do log "starting worker $k of $SHARDS"; start_eval "$k" && { PID[$k]=$LAST_PID; PIDS+=("$LAST_PID"); }; done
  for k in $(seq 0 $((SHARDS - 1))); do if [ -n "${PID[$k]}" ]; then wait "${PID[$k]}"; RC[$k]=$?; else RC[$k]=1; fi; done
  PIDS=()
  for k in $(seq 0 $((SHARDS - 1))); do
    case ${RC[$k]} in 0) ;; *) log "worker $k: FAILED (exit ${RC[$k]}) - see eval_${SYSTEM}_s$k.log"; tail -5 "eval_${SYSTEM}_s$k.log"; STATUS=failed ;; esac
  done
  if [ "$STATUS" = ok ]; then
    log "all workers finished; final pass (collects every row, retries any failed ones, writes the summary)"
    start_eval final && { PIDS=("$LAST_PID"); wait "$LAST_PID"; rc=$?; PIDS=(); } || rc=1
    case $rc in 0) ;; *) log "final pass FAILED (exit $rc) - see eval_${SYSTEM}.log"; tail -5 "eval_${SYSTEM}.log"; STATUS=failed ;; esac
  fi
else
  log "starting single worker"
  start_eval final && { PIDS=("$LAST_PID"); wait "$LAST_PID"; rc=$?; PIDS=(); } || rc=1
  case $rc in 0) ;; *) log "FAILED (exit $rc) - see eval_${SYSTEM}.log"; tail -5 "eval_${SYSTEM}.log"; STATUS=failed ;; esac
fi

# ---- 3. report ------------------------------------------------------------------------------------------------------
rows=$(cat "$OUT_DIR/$SYSTEM"/rows*.jsonl 2>/dev/null | wc -l)
log "$rows row records saved in $OUT_DIR/$SYSTEM/"
if [ "$STATUS" = ok ] && [ -f "$OUT_DIR/$SYSTEM/summary.json" ]; then
  if [ "$LIMIT" = "0" ] && [ -f "$OUT_DIR/paper_opt/per_example.csv" ]; then
    log "comparison with paper_opt:"; "$PY" compare_systems.py --results_dir "$OUT_DIR" --baseline paper_opt --systems paper_opt "$SYSTEM" 2>&1 | tee "$OUT_DIR/compare_actor_critic.txt"
  fi
  log "ALL DONE"; exit 0
fi
exit 1
