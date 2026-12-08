#!/bin/bash
#SBATCH --job-name=papillon-serve
#SBATCH --partition=rtx6000-fullgpu
#SBATCH --gres=gpu:rtx_pro:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=serve-%j.out
#SBATCH --error=serve-%j.err
# ONE server (no vLLM) offering: BASE_NAME (base model) and papillon-sft-v1 (base + LoRA adapter), port 8000.
#  sbatch --export=ALL,MODEL_PATH=$HOME/papillon/models/Llama-3.1-8B-Instruct,BASE_NAME=llama31-8b-base,ADAPTER_PATH=$HOME/papillon/runs/sft_v1/adapter serve_hf.sbatch
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${MODEL_PATH:?MODEL_PATH not set}" "${BASE_NAME:?BASE_NAME not set}" "${ADAPTER_PATH:?ADAPTER_PATH not set}"
[ -f "$ADAPTER_PATH/adapter_model.safetensors" ] || { echo "No adapter at $ADAPTER_PATH"; exit 1; }
module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-pytorch}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "=========================================="
echo "SERVING ON NODE: $(hostname)   PORT: 8000   MODELS: $BASE_NAME + papillon-sft-v1"
echo "=========================================="
python serve_hf.py --model_path "$MODEL_PATH" --base_name "$BASE_NAME" --adapter_path "$ADAPTER_PATH" --adapter_name papillon-sft-v1 --port 8000
