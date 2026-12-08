#!/bin/bash
# usage: scripts/submit.sh {smoke|pilot|full} [partition]
#   partitions (from the cluster manual): rtx6000-mig (default) | rtx6000-fullgpu | h200-mig | h200-fullgpu
# env:   ACCOUNT=<slurm account>  GENERATE_GOLD=0|1  WORKERS=<n>  RUN_TAG=<name>
# examples:
#   scripts/submit.sh smoke
#   ACCOUNT=myacct scripts/submit.sh pilot rtx6000-fullgpu
#   GENERATE_GOLD=0 scripts/submit.sh full          # reuse existing gold responses
cd "$(dirname "$0")/.."
PRESET=${1:-smoke}; PART=${2:-rtx6000-mig}; ACCOUNT=${ACCOUNT:-f200691005}
case "$PART" in
  rtx6000-mig)     GRES=gpu:1g.24gb:1 ;;
  rtx6000-fullgpu) GRES=gpu:rtx_pro:1 ;;
  h200-fullgpu)    GRES=gpu:h200:1 ;;
  h200-mig)        GRES=gpu:1g.18gb:1 ;;
  *) echo "unknown partition $PART"; exit 1 ;;
esac
case "$PRESET" in
  smoke) export EVAL_N=20  NEG_N=10 WORKERS=${WORKERS:-8}  RUN_TAG=${RUN_TAG:-smoke} ;;
  pilot) export EVAL_N=200 NEG_N=50 WORKERS=${WORKERS:-4} RUN_TAG=${RUN_TAG:-pilot} ;;
  full)  export EVAL_N=    NEG_N=   WORKERS=${WORKERS:-4} RUN_TAG=${RUN_TAG:-main} ;;
  *) echo "preset must be smoke|pilot|full"; exit 1 ;;
esac
export GENERATE_GOLD=${GENERATE_GOLD:-1}
mkdir -p logs
sbatch --account="$ACCOUNT" --partition="$PART" --gres="$GRES" --export=ALL scripts/02_run.sbatch
echo "preset=$PRESET partition=$PART gres=$GRES account=$ACCOUNT run_tag=$RUN_TAG   (watch: squeue -u \$USER ; tail -f logs/papillon-asq-*.out)"
