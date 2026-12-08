#!/bin/bash
#SBATCH --job-name=pupa-hi
#SBATCH --partition=rtx6000-fullgpu
#SBATCH --gres=gpu:rtx_pro:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
##SBATCH --account=YOUR_ACCOUNT      # the cluster manual's sample scripts use --account=faculty1; enable if required
#SBATCH --output=pupa-hi-%j.out
#SBATCH --error=pupa-hi-%j.err

set -euo pipefail

# Adjust to your account/environment.
PROJECT_DIR="$HOME/pupa_hindi_pipeline"
INPUT_CSV="$PROJECT_DIR/PUPA_TNB.csv"
OUTDIR="$PROJECT_DIR/output"
ENV_NAME="pupa-hindi"
export HF_HOME="$PROJECT_DIR/hf_cache"   # model weights cache; pre-download on the master node (see README)
export HF_HUB_OFFLINE=1

cd "$PROJECT_DIR"
module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$ENV_NAME"

# Add --resume to continue an interrupted run.
python pupa_hindi_pipeline.py \
  --input "$INPUT_CSV" \
  --outdir "$OUTDIR" \
  --max-input-tokens 200 \
  --batch-size 8 \
  --num-beams 5 \
  --max-new-tokens 256 \
  --pii-mode consistent \
  --no-cache
  # add '\' after --no-cache and a final line '  --comet' to enable COMETKiwi (needs its own gated model + login)
