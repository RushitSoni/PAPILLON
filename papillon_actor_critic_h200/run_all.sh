#!/bin/bash
# Actor-critic PAPILLON, run the same way as the successful runs:
#   server : serve_hf.py on a GPU node, started with sbatch. GPU=h200 (DEFAULT in this bundle: h200-fullgpu, gpu:h200:1, serve_hf_h200.sbatch)
#            or GPU=rtx (rtx6000-fullgpu, gpu:rtx_pro:1, serve_hf_rtx.sbatch = the original setup of job 1010)
#   eval   : eval_actor_critic.py on the master node, talking straight to the GPU node (no tunnel)  (like run_eval.sh)
# Auto-stop : the eval is killed after MAX_HOURS (default 8) and the server job is cancelled. Everything is resumable:
#   rows are checkpointed one by one in results/actor_critic/rows*.jsonl, so running the SAME command again continues.
# The 237 rows are split over SHARDS parallel workers (default 2) that share the one server, like your earlier parallel runs;
# when they finish, one final pass writes summary.json / per_example.csv / loop_details.csv.
#
#   bash run_all.sh --check        # setup check only, submits nothing
#   LIMIT=5 bash run_all.sh        # smoke test (5 rows, writes results_smoke/)
#   bash launch.sh                 # full run in the background (survives logout)   <- normal use
# Env (all optional): GPU=h200|rtx  MAX_HOURS=8  SHARDS=2  MAX_LOOPS=5  LIMIT=0  OUT_DIR  MODEL_PATH  BASE_NAME  PORT  VENV
cd "$(dirname "$0")" || exit 1
HERE=$PWD
ts() { date '+%F %T'; }
log() { echo "[$(ts)] $*"; }

CHECK=0
for a in "$@"; do case "$a" in --check) CHECK=1 ;; *) echo "unknown argument: $a (only --check is accepted)"; exit 2 ;; esac; done
SYSTEM=actor_critic
GPU=${GPU:-h200}
case "$GPU" in
  h200) SBATCH_FILE=serve_hf_h200.sbatch; PARTITION=h200-fullgpu ;;
  rtx)  SBATCH_FILE=serve_hf_rtx.sbatch;  PARTITION=rtx6000-fullgpu ;;
  *) echo "unknown GPU=$GPU (use h200 or rtx)"; exit 2 ;;
esac
MAX_HOURS=${MAX_HOURS:-8}
MAX_SECONDS=${MAX_SECONDS:-$((MAX_HOURS * 3600))}
QUEUE_WAIT_MIN=${QUEUE_WAIT_MIN:-180}      # max wait for the GPU job to start (not counted in the budget)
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
log "setup OK: gpu=$GPU ($PARTITION) venv=$VENV model=$MODEL_PATH shards=$SHARDS max_loops=$MAX_LOOPS budget=${MAX_SECONDS}s out=$OUT_DIR"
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
  total=$(( (MAX_SECONDS + 59) / 60 + 30 )); tl=$(printf '%d:%02d:00' $((total / 60)) $((total % 60)))
  SERVER_JOB=$(sbatch --parsable --time="$tl" --export=ALL,MODEL_PATH="$MODEL_PATH",BASE_NAME="$BASE_NAME" "$SBATCH_FILE") || { log "sbatch failed"; SERVER_JOB=""; exit 1; }
  SERVER_JOB=${SERVER_JOB%%;*}; echo "$SERVER_JOB" > "$SERVER_JOB_FILE"
  log "submitted server job $SERVER_JOB ($PARTITION, time limit $tl)"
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

# ---- 2. evaluation: SHARDS parallel workers, then one final pass, all under one wall-clock budget -------------------
export PYTHONUTF8=1 PYTHONUNBUFFERED=1
EXTRA=(); [ "$LIMIT" != "0" ] && EXTRA+=(--limit "$LIMIT")
DEADLINE=$(( $(date +%s) + MAX_SECONDS ))
log "eval clock started: stops automatically at $(date -d "@$DEADLINE" '+%F %T') (${MAX_SECONDS}s)"
start_eval() {   # $1 = shard index (or "final"), sets LAST_PID (a function, not $(...), so that `wait` works)
  local k=$1 remain=$(( DEADLINE - $(date +%s) )) sh=() lg="eval_${SYSTEM}.log"
  [ "$remain" -lt 30 ] && return 1
  if [ "$k" != final ]; then sh=(--shard "$k" --num_shards "$SHARDS"); lg="eval_${SYSTEM}_s$k.log"; fi
  timeout -k 60 "${remain}s" "$PY" eval_actor_critic.py --repo papillon_repo --data_file "$DATA" \
    --openai_model openai/gpt-4o-mini --api_base "${API_BASE:-https://aicredits.in/v1}" --out_dir "$OUT_DIR" \
    --local_host "$NODE" --local_port "$PORT" --local_model_name "$BASE_NAME" \
    --prompt_file ORIGINAL_LLAMA31_8B --max_loops "$MAX_LOOPS" --system_name "$SYSTEM" "${sh[@]}" "${EXTRA[@]}" >> "$lg" 2>&1 &
  LAST_PID=$!
}
STATUS=ok
if [ "$SHARDS" -gt 1 ]; then
  declare -A PID; declare -A RC
  for k in $(seq 0 $((SHARDS - 1))); do log "starting worker $k of $SHARDS"; start_eval "$k" && { PID[$k]=$LAST_PID; PIDS+=("$LAST_PID"); }; done
  for k in $(seq 0 $((SHARDS - 1))); do if [ -n "${PID[$k]}" ]; then wait "${PID[$k]}"; RC[$k]=$?; else RC[$k]=124; fi; done
  PIDS=()
  for k in $(seq 0 $((SHARDS - 1))); do
    case ${RC[$k]} in 0) ;; 124|137) log "worker $k: TIME BUDGET REACHED"; [ "$STATUS" = ok ] && STATUS=timeout ;; *) log "worker $k: FAILED (exit ${RC[$k]}) - see eval_${SYSTEM}_s$k.log"; tail -5 "eval_${SYSTEM}_s$k.log"; STATUS=failed ;; esac
  done
  if [ "$STATUS" = ok ]; then
    log "all workers finished; final pass (collects every row, retries any failed ones, writes the summary)"
    start_eval final && { PIDS=("$LAST_PID"); wait "$LAST_PID"; rc=$?; PIDS=(); } || rc=124
    case $rc in 0) ;; 124|137) log "final pass: TIME BUDGET REACHED"; STATUS=timeout ;; *) log "final pass FAILED (exit $rc) - see eval_${SYSTEM}.log"; tail -5 "eval_${SYSTEM}.log"; STATUS=failed ;; esac
  fi
else
  log "starting single worker"
  start_eval final && { PIDS=("$LAST_PID"); wait "$LAST_PID"; rc=$?; PIDS=(); } || rc=124
  case $rc in 0) ;; 124|137) log "TIME BUDGET REACHED"; STATUS=timeout ;; *) log "FAILED (exit $rc) - see eval_${SYSTEM}.log"; tail -5 "eval_${SYSTEM}.log"; STATUS=failed ;; esac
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
[ "$STATUS" = timeout ] && { log "stopped by the time budget; run the same command again to resume exactly where it stopped"; exit 3; }
exit 1
