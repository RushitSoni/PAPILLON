#!/bin/bash
# Runs smoke -> pilot -> full (split mode, from the MASTER node) and stops at the first stage that still has errors.
# Each stage is resumable: rerunning a tag skips finished rows and retries rows whose last attempt errored.
# usage:  cd ~/papillon_asq_phi && WORKERS=4 nohup bash scripts/run_all.sh > logs/run_all.out 2>&1 &
#         STAGES="smoke" bash scripts/run_all.sh        # run only some stages
set -uo pipefail
cd "$(dirname "$0")/.."
ACCOUNT=${ACCOUNT:-f200691005}
export WORKERS=${WORKERS:-4}
STAGES=${STAGES:-"smoke pilot main"}
MAX_PASSES=${MAX_PASSES:-3}


# keep scripts consistent with this cluster (harmless if already done)
sed -i "s/faculty1/$ACCOUNT/" scripts/*.sbatch scripts/*.sh 2>/dev/null || true

server_ok() {
  [ -f logs/ollama_endpoint.txt ] && curl -s -m 10 "http://$(cat logs/ollama_endpoint.txt)/api/tags" | grep -q llama3.1
}
ensure_server() {
  if server_ok; then return 0; fi
  echo "[$(date +%T)] model server not reachable; submitting a new one"
  rm -f logs/ollama_endpoint.txt
  sbatch --account="$ACCOUNT" scripts/03_ollama_server.sbatch
  for _ in $(seq 1 90); do sleep 10; server_ok && { echo "server up: $(cat logs/ollama_endpoint.txt)"; return 0; }; done
  echo "ERROR: server did not come up (check squeue / logs/ollama-srv-*.out)"; return 1
}

count_errors() {   # prints number of qids whose LAST row is an error, across all systems in runs/<tag>
  python3 - "$1" <<'PY'
import glob, json, sys
tag = sys.argv[1]; bad = 0
for f in glob.glob(f"runs/{tag}/*.jsonl"):
    last = {}
    for l in open(f):
        l = l.strip()
        if not l: continue
        r = json.loads(l); last[r.get("qid")] = r
    bad += sum(1 for r in last.values() if r.get("error"))
print(bad)
PY
}

run_stage() {   # run_stage <tag> <eval_n> <neg_n>
  local tag=$1 en=$2 nn=$3
  for pass in $(seq 1 "$MAX_PASSES"); do
    ensure_server || return 1
    echo "[$(date +%T)] stage=$tag pass=$pass/$MAX_PASSES workers=$WORKERS"
    RUN_TAG=$tag EVAL_N=$en NEG_N=$nn WORKERS=$WORKERS bash scripts/04_run_on_master.sh
    local rc=$? errs; errs=$(count_errors "$tag")
    echo "[$(date +%T)] stage=$tag rc=$rc unresolved_errors=$errs"
    [ "$rc" -eq 0 ] && [ -s "runs/$tag/summary.csv" ] && [ "$errs" -eq 0 ] && { echo "stage $tag OK"; return 0; }
    sleep 30
  done
  echo "STOP: stage $tag still has errors or no summary after $MAX_PASSES passes. Lower WORKERS (try 2) and rerun."
  return 1
}

for s in $STAGES; do
  case $s in
    smoke) run_stage smoke 20 10 ;;
    pilot) run_stage pilot 200 50 ;;
    main)  run_stage main "" "" ;;
    *) echo "unknown stage $s"; exit 2 ;;
  esac || exit 1
done
echo "[$(date +%T)] ALL REQUESTED STAGES DONE"
