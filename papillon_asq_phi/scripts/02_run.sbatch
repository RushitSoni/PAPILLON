#!/bin/bash -l
#SBATCH --job-name=papillon-asq
#SBATCH --account=f200691005
#SBATCH --partition=rtx6000-mig
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# SINGLE-NODE MODE: Ollama (local model) and the experiment driver run on the same GPU node.
# Needs internet from the compute node (for the remote API). Normally launched via scripts/submit.sh.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/common.sh
load_env; load_key
export PATH=$HOME/opt/ollama/bin:$PATH
echo "node: $(hostname) | GPUs: ${CUDA_VISIBLE_DEVICES:-none}"; nvidia-smi -L || true
start_ollama 127.0.0.1:11434
trap 'kill ${OLLAMA_PID:-0} 2>/dev/null || true' EXIT
export LOCAL_API_BASE=http://127.0.0.1:11434/v1
run_notebook
echo "done: results in runs/${RUN_TAG}/"
