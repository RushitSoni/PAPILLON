#!/bin/bash
#SBATCH --job-name=papillon-sft
#SBATCH --account=YOUR_ACCOUNT        # <-- the account from your sample scripts (e.g. faculty1). Delete the line if not needed.
#SBATCH --partition=h200-fullgpu      # 141 GB Hopper GPU: safest for torch + vLLM. (rtx6000-fullgpu = Blackwell, newer-software risk)
#SBATCH --gres=gpu:h200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=train-%j.out
#SBATCH --error=train-%j.err
# Submit:  sbatch --export=ALL,MODEL_PATH=/home/USER/models/Llama-3.1-8B-Instruct,DATA_DIR=/home/USER/papillon/sft_dspy,OUT_DIR=/home/USER/papillon/runs/sft_v1 train.sbatch
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-pytorch}"      # needs torch, transformers, peft, accelerate (see README)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "host: $(hostname)"; nvidia-smi
python train_lora.py --model_path "$MODEL_PATH" --train_file "$DATA_DIR/train.jsonl" \
       --val_file "$DATA_DIR/val.jsonl" --out_dir "$OUT_DIR"
