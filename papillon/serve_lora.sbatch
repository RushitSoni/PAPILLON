#!/bin/bash
#SBATCH --job-name=papillon-serve
#SBATCH --partition=h200-fullgpu
#SBATCH --gres=gpu:h200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=serve-%j.out
#SBATCH --error=serve-%j.err
# Serves the BASE model AND the LoRA adapter (name: papillon-sft-v1) on ONE server, port 8000.
#  sbatch --export=ALL,MODEL_PATH=$HOME/papillon/models/Llama-3.1-8B-Instruct,SERVED_NAME=llama31-8b-base,ADAPTER_PATH=$HOME/papillon/runs/sft_v1/adapter serve_lora.sbatch
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${MODEL_PATH:?MODEL_PATH not set}" "${SERVED_NAME:?SERVED_NAME not set}" "${ADAPTER_PATH:?ADAPTER_PATH not set}"
[ -f "$ADAPTER_PATH/adapter_model.safetensors" ] || { echo "No adapter at $ADAPTER_PATH"; exit 1; }
module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-pytorch}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "=========================================="
echo "SERVING ON NODE: $(hostname)   PORT: 8000   MODELS: $SERVED_NAME + papillon-sft-v1 (LoRA)"
echo "=========================================="
python -m vllm.entrypoints.openai.api_server --model "$MODEL_PATH" --served-model-name "$SERVED_NAME" \
       --enable-lora --max-lora-rank 32 --lora-modules papillon-sft-v1="$ADAPTER_PATH" \
       --host 0.0.0.0 --port 8000 --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.90
