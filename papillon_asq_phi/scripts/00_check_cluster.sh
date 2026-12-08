#!/bin/bash
# Run on the master node. Tells you (1) which Slurm account/partitions you may use,
# (2) whether COMPUTE nodes can reach the internet (the manual does not say).
#   ACCOUNT=<your_account> bash scripts/00_check_cluster.sh
cd "$(dirname "$0")/.."
ACCOUNT=${ACCOUNT:-f200691005}
echo "== modules =="; module avail 2>&1 | grep -i -E "anaconda|cuda|ollama" || true
echo; echo "== partitions =="; sinfo -o "%P %a %l %D %G"
echo; echo "== your Slurm associations (use the 'Account' value as ACCOUNT) =="
sacctmgr -n show assoc user="$USER" format=account,partition,qos 2>/dev/null || echo "(sacctmgr not available to you)"
echo; echo "== internet from a COMPUTE node (account=$ACCOUNT, partition=cpu) =="
for url in https://api.aicredits.in/v1/models https://raw.githubusercontent.com/JamesWeatherhead/asq-phi/main/README.md https://ollama.com; do
  printf '%s -> ' "$url"
  srun --account="$ACCOUNT" --partition=cpu --ntasks=1 --time=00:02:00 \
       curl -sS -m 20 -o /dev/null -w '%{http_code}\n' "$url" 2>&1 | tail -1
done
echo
echo "Any HTTP code (even 401/403) = reachable. 'Could not resolve host' / timeout = NO internet from compute nodes:"
echo "use SPLIT MODE (scripts/03_ollama_server.sbatch + scripts/04_run_on_master.sh) instead of scripts/submit.sh."
