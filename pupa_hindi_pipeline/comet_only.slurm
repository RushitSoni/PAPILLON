#!/bin/bash
#SBATCH --job-name=pupa-comet
#SBATCH --partition=rtx6000-fullgpu
#SBATCH --gres=gpu:rtx_pro:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
##SBATCH --account=YOUR_ACCOUNT      # enable if your cluster requires it
#SBATCH --output=pupa-comet-%j.out
#SBATCH --error=pupa-comet-%j.err

set -euo pipefail

PROJECT_DIR="$HOME/pupa_hindi_pipeline"
INPUT_CSV="$PROJECT_DIR/PUPA_TNB.csv"
OUTDIR="${OUTDIR:-$PROJECT_DIR/output}"     # override for the smoke test
EXTRA="${EXTRA:-}"                          # e.g. EXTRA="--limit 5" for the smoke test
ENV_NAME="pupa-hindi"
export HF_HOME="$PROJECT_DIR/hf_cache"
export HF_HUB_OFFLINE=1

cd "$PROJECT_DIR"
module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$ENV_NAME"

# Same settings as the full translation run. --resume skips all finished translations
# and only scores the saved pairs in comet_pairs.jsonl.
python pupa_hindi_pipeline.py \
  --input "$INPUT_CSV" \
  --outdir "$OUTDIR" \
  --max-input-tokens 200 \
  --batch-size 8 \
  --num-beams 5 \
  --max-new-tokens 256 \
  --pii-mode consistent \
  --no-cache \
  --resume \
  --comet \
  $EXTRA
