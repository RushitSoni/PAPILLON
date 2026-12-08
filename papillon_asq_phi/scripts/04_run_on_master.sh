#!/bin/bash
# SPLIT MODE driver, run on the MASTER node after scripts/03_ollama_server.sbatch is RUNNING.
# usage: EVAL_N=200 NEG_N=50 WORKERS=16 RUN_TAG=pilot nohup bash scripts/04_run_on_master.sh > logs/driver.out 2>&1 &
# (mostly waits on the network; check your site policy for long jobs on the login node, or use tmux)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
load_env; load_key
[ -f logs/ollama_endpoint.txt ] || { echo "start the server first: sbatch scripts/03_ollama_server.sbatch"; exit 1; }
export LOCAL_API_BASE="http://$(cat logs/ollama_endpoint.txt)/v1"
export RUN_TAG=${RUN_TAG:-main} WORKERS=${WORKERS:-4} GENERATE_GOLD=${GENERATE_GOLD:-1}
echo "local model endpoint: $LOCAL_API_BASE"
run_notebook
