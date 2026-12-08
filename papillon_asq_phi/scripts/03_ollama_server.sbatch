#!/bin/bash -l
#SBATCH --job-name=ollama-srv
#SBATCH --account=f200691005
#SBATCH --partition=rtx6000-mig
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# SPLIT MODE (use only if compute nodes have NO internet): this job serves the local model on a GPU node.
# The experiment driver then runs on the master node (internet) via scripts/04_run_on_master.sh.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/common.sh
load_env
export PATH=$HOME/opt/ollama/bin:$PATH
start_ollama 0.0.0.0:11434
echo "$(hostname):11434" > logs/ollama_endpoint.txt
echo "Ollama serving at $(cat logs/ollama_endpoint.txt)"
wait "$OLLAMA_PID"
