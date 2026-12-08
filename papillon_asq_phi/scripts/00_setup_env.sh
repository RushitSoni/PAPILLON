#!/bin/bash
# Run ONCE on the master node:  bash scripts/00_setup_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
module purge; module load anaconda3-2025-12-2
source "$CONDA_SH"
conda create -y -n "$CONDA_ENV" python=3.12
conda activate "$CONDA_ENV"
pip install -r requirements.txt
python -c "import dspy, litellm, pandas; print('dspy', dspy.__version__, '| litellm OK | pandas', pandas.__version__)"
echo "Environment '$CONDA_ENV' ready. Next: scripts/00_check_cluster.sh, then scripts/01_prefetch.sh"
