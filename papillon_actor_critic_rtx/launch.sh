#!/bin/bash
# Starts run_all.sh in the background so it survives logout.  Usage: bash launch.sh   (GPU=rtx default = RTX PRO 6000; GPU=h200 bash launch.sh for the H200 node)
cd "$(dirname "$0")" || exit 1
[ -n "$OPENAI_API_KEY" ] || { echo "First:  export OPENAI_API_KEY=your_aicredits_key"; exit 1; }
bash run_all.sh --check || exit 1
nohup setsid bash run_all.sh >> run_all.log 2>&1 &
echo "started (pid $!). Follow:  tail -f run_all.log     Progress:  python monitor_eval.py --systems paper_opt actor_critic"
