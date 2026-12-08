#!/bin/bash
#SBATCH --job-name=pupa-comet-upd
#SBATCH --partition=rtx6000-fullgpu
#SBATCH --gres=gpu:rtx_pro:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=pupa-comet-upd-%j.out
#SBATCH --error=pupa-comet-upd-%j.err

set -euo pipefail

PROJECT_DIR="$HOME/pupa_hindi_pipeline"
INPUT_CSV="${INPUT_CSV:-$PROJECT_DIR/PUPA_TNB_updated.csv}"
OUTDIR="${OUTDIR:-$PROJECT_DIR/comet_updated}"
export HF_HOME="$PROJECT_DIR/hf_cache"
export HF_HUB_OFFLINE=1

cd "$PROJECT_DIR"
module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate pupa-hindi

python score_updated_comet.py \
  --input "$INPUT_CSV" \
  --old-input "$PROJECT_DIR/PUPA_TNB.csv" \
  --old-output "$PROJECT_DIR/output" \
  --outdir "$OUTDIR" \
  --batch-size 16
