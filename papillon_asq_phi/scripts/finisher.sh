#!/bin/bash
# Waits for run_all.sh (PID given) to exit, then optionally uploads results and always releases the GPU.
# usage: nohup bash scripts/finisher.sh <PID> > logs/finisher.out 2>&1 &
PID=${1:?need run_all.sh PID}
cd "$(dirname "$0")/.."
while kill -0 "$PID" 2>/dev/null; do sleep 60; done
echo "[$(date +%F\ %T)] run_all.sh exited"
if [ -s runs/main/summary.csv ]; then echo "result: SUCCESS (summary.csv present)"; else echo "result: NO summary.csv (run failed or incomplete)"; fi
tar czf "$HOME/papillon_results_$(date +%F_%H%M).tgz" runs data/gold_responses.jsonl papillon_asq_phi.ipynb scripts logs/run_all.out 2>/dev/null && echo "archive written in $HOME"
if command -v rclone >/dev/null && rclone listremotes 2>/dev/null | grep -q '^gdrive:'; then
  rclone copy "$HOME"/papillon_results_*.tgz gdrive:papillon_results/ && echo "uploaded to Google Drive" || echo "Drive upload FAILED"
fi
scancel --name=ollama-srv -u "$USER" && echo "GPU server job cancelled"
echo "[$(date +%F\ %T)] finisher done"
