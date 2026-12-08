#!/bin/bash
#SBATCH --job-name=papillon-serve
#SBATCH --account=YOUR_ACCOUNT        # <-- same as in train.sbatch; delete if not needed
#SBATCH --partition=h200-fullgpu
#SBATCH --gres=gpu:h200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=serve-%j.out
#SBATCH --error=serve-%j.err
# Serves ONE model with an OpenAI-compatible API on port 8000. Use a UNIQUE SERVED_NAME per model.
#  base : sbatch --export=ALL,MODEL_PATH=/home/USER/models/Llama-3.1-8B-Instruct,SERVED_NAME=llama31-8b-base serve_vllm.sbatch
#  SFT  : sbatch --export=ALL,MODEL_PATH=/home/USER/papillon/runs/sft_v1/merged,SERVED_NAME=papillon-sft-v1 serve_vllm.sbatch
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-pytorch}"      # needs vllm in this env (check: python -c "import vllm")
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "=========================================="
echo "SERVING ON NODE: $(hostname)   PORT: 8000   MODEL NAME: $SERVED_NAME"
echo "=========================================="
python -m vllm.entrypoints.openai.api_server --model "$MODEL_PATH" --served-model-name "$SERVED_NAME" \
       --host 0.0.0.0 --port 8000 --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.90
