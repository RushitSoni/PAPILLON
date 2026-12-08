#!/bin/bash
#SBATCH --job-name=papillon-serve
#SBATCH --partition=h200-fullgpu
#SBATCH --gres=gpu:h200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=serve-%j.out
#SBATCH --error=serve-%j.err
# FALLBACK H200 variant of serve_hf_rtx.sbatch (not used by default) (only --partition and --gres differ; modules, env and server flags are identical).
# GPU: H200 NVL 141GB on gpunode2, partition h200-fullgpu, gres gpu:h200:1 (see the cluster manual).
# ONE HF-transformers server (no vLLM) offering BASE_NAME (the base Llama-3.1-8B-Instruct), port 8000.
# Normally started by run_all.sh. No --time limit is set here. Manual start:
#   sbatch --export=ALL,MODEL_PATH=$HOME/papillon/models/Llama-3.1-8B-Instruct,BASE_NAME=llama31-8b-base serve_hf_h200.sbatch
# (Optional, to serve the SFT adapter too exactly like job 1010: add ADAPTER_PATH=$HOME/papillon/runs/sft_v1/adapter)
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${MODEL_PATH:?MODEL_PATH not set}" "${BASE_NAME:?BASE_NAME not set}"
ADAPTER_ARGS=""
if [ -n "${ADAPTER_PATH:-}" ]; then
  [ -f "$ADAPTER_PATH/adapter_model.safetensors" ] || { echo "No adapter at $ADAPTER_PATH"; exit 1; }
  ADAPTER_ARGS="--adapter_path $ADAPTER_PATH --adapter_name papillon-sft-v1"
fi
module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-pytorch}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "=========================================="
echo "SERVING ON NODE: $(hostname)   PORT: 8000   MODELS: $BASE_NAME ${ADAPTER_PATH:+ + papillon-sft-v1}"
echo "=========================================="
python serve_hf.py --model_path "$MODEL_PATH" --base_name "$BASE_NAME" $ADAPTER_ARGS --port 8000
