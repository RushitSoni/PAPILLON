#!/bin/bash
# Run the two privacy-class pipelines (rm_high, rm_med_high) the same way the successful runs were done:
#   server : serve_hf.py on the RTX PRO 6000 node (partition rtx6000-fullgpu), started with sbatch  (like job 1010)
#   eval   : eval_papillon_exact.py on the master node, talking straight to the GPU node (no tunnel)  (like run_eval.sh)
# Auto-stop : the eval is killed after MAX_HOURS (default 6) and the server job is cancelled. Everything is resumable:
#   rows are checkpointed one by one in results/<system>/rows.jsonl, so running the SAME command again continues.
#
#   bash run_all.sh --check                  # setup check only, submits nothing
#   LIMIT=5 bash run_all.sh                  # smoke test (5 rows, writes results_smoke/)
#   bash launch.sh                           # full run in the background (survives logout)  <- normal use
#   bash launch.sh rm_low_med_high           # only one pipeline (rm_high / rm_med_high / rm_low_med_high)
# Env (all optional): MAX_HOURS=6  PARALLEL=1|0  AGG=paper_opt|zeroshot  LIMIT=0  OUT_DIR  MODEL_PATH  BASE_NAME  PORT  VENV
cd "$(dirname "$0")" || exit 1
HERE=$PWD
ts() { date '+%F %T'; }
log() { echo "[$(ts)] $*"; }

CHECK=0; SYSTEMS=()
for a in "$@"; do case "$a" in --check) CHECK=1 ;; rm_high|rm_med_high|rm_low_med_high) SYSTEMS+=("$a") ;; *) echo "unknown argument: $a (use --check, rm_high, rm_med_high, rm_low_med_high)"; exit 2 ;; esac; done
[ ${#SYSTEMS[@]} -eq 0 ] && SYSTEMS=(rm_high rm_med_high rm_low_med_high)

MAX_HOURS=${MAX_HOURS:-6}
MAX_SECONDS=${MAX_SECONDS:-$((MAX_HOURS * 3600))}
QUEUE_WAIT_MIN=${QUEUE_WAIT_MIN:-180}      # max wait for the GPU job to start (not counted in the 6 h)
READY_WAIT_MIN=${READY_WAIT_MIN:-30}       # max wait for the model to load
MODEL_PATH=${MODEL_PATH:-$HOME/papillon/models/Llama-3.1-8B-Instruct}
BASE_NAME=${BASE_NAME:-llama31-8b-base}
PORT=${PORT:-8000}
AGG=${AGG:-paper_opt}
LIMIT=${LIMIT:-0}
PARALLEL=${PARALLEL:-1}      # 1 = both pipelines at the same time on the one server (as your earlier parallel runs); 0 = one after the other
OUT_DIR=${OUT_DIR:-results}; [ "$LIMIT" != "0" ] && [ "$OUT_DIR" = "results" ] && OUT_DIR=results_smoke
DATA=papillon_repo/pupa/PUPA_TNB.csv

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
command -v sinfo >/dev/null && sinfo -h -p rtx6000-fullgpu -o "%P %a %D %t" | sed 's/^/[sinfo] /'
if [ "$problems" -gt 0 ]; then log "$problems problem(s) found - fix them and run again"; exit 1; fi
log "setup OK: venv=$VENV model=$MODEL_PATH systems=${SYSTEMS[*]} aggregator=$AGG budget=${MAX_SECONDS}s out=$OUT_DIR"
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
  SERVER_JOB=$(sbatch --parsable --time="$tl" --export=ALL,MODEL_PATH="$MODEL_PATH",BASE_NAME="$BASE_NAME" serve_hf_rtx.sbatch) || { log "sbatch failed"; SERVER_JOB=""; exit 1; }
  SERVER_JOB=${SERVER_JOB%%;*}; echo "$SERVER_JOB" > "$SERVER_JOB_FILE"
  log "submitted server job $SERVER_JOB (rtx6000-fullgpu, time limit $tl)"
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
log "server ready: http://$NODE:$PORT  model=$BASE_NAME"

# ---- 2. evaluations, under one wall-clock budget ------------------------------------------------------------------
export PYTHONUTF8=1 PYTHONUNBUFFERED=1
EXTRA=(); [ "$LIMIT" != "0" ] && EXTRA+=(--limit "$LIMIT")
DEADLINE=$(( $(date +%s) + MAX_SECONDS ))
log "eval clock started: stops automatically at $(date -d "@$DEADLINE" '+%F %T') (${MAX_SECONDS}s)"
start_eval() {   # $1 = system; sets LAST_PID (a function, not $(...), so that `wait` works)
  local s=$1 remain=$(( DEADLINE - $(date +%s) ))
  [ "$remain" -lt 30 ] && return 1
  timeout -k 60 "${remain}s" "$PY" eval_papillon_exact.py --repo papillon_repo --data_file "$DATA" \
    --openai_model openai/gpt-4o-mini --api_base https://aicredits.in/v1 --out_dir "$OUT_DIR" \
    --local_host "$NODE" --local_port "$PORT" --local_model_name "$BASE_NAME" \
    --level "$s" --aggregator "$AGG" --system_name "$s" "${EXTRA[@]}" >> "eval_$s.log" 2>&1 &
  LAST_PID=$!
}
declare -A RC
if [ "$PARALLEL" = 1 ]; then
  declare -A PID
  for s in "${SYSTEMS[@]}"; do log "starting $s (parallel)"; start_eval "$s" && { PID[$s]=$LAST_PID; PIDS+=("$LAST_PID"); }; done
  for s in "${SYSTEMS[@]}"; do if [ -n "${PID[$s]}" ]; then wait "${PID[$s]}"; RC[$s]=$?; else RC[$s]=124; fi; done
else
  for s in "${SYSTEMS[@]}"; do
    log "starting $s"; start_eval "$s" || { RC[$s]=124; continue; }
    PIDS=("$LAST_PID"); wait "$LAST_PID"; RC[$s]=$?
  done
fi
PIDS=()

# ---- 3. report ------------------------------------------------------------------------------------------------------
ALL_OK=1; TIMED=0
for s in "${SYSTEMS[@]}"; do
  if [ -f "$OUT_DIR/$s/rows.jsonl" ]; then rows=$(wc -l < "$OUT_DIR/$s/rows.jsonl"); else rows=0; fi
  case ${RC[$s]} in
    0) log "$s: FINISHED ($rows rows logged)" ;;
    124|137) log "$s: TIME BUDGET REACHED - stopped; $rows rows saved"; ALL_OK=0; TIMED=1 ;;
    *) log "$s: FAILED (exit ${RC[$s]}) - see eval_$s.log"; tail -5 "eval_$s.log"; ALL_OK=0 ;;
  esac
done
if [ "$LIMIT" = "0" ] && ls "$OUT_DIR"/rm_*/per_example.csv >/dev/null 2>&1; then
  log "running the trade-off analysis"; "$PY" tradeoff_analysis.py --results_dir "$OUT_DIR" --out_dir "$OUT_DIR/analysis" > "$OUT_DIR/analysis.log" 2>&1 \
    && log "analysis written to $OUT_DIR/analysis/" || log "analysis failed (see $OUT_DIR/analysis.log)"
fi
if [ "$ALL_OK" = 1 ]; then log "ALL DONE"; exit 0; fi
[ "$TIMED" = 1 ] && log "run the same command again to resume exactly where it stopped"
exit $([ "$TIMED" = 1 ] && echo 3 || echo 1)
