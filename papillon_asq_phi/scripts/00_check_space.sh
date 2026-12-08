#!/bin/bash
# Run FIRST, on the master node:  bash scripts/00_check_space.sh
# Everything (conda env, Ollama model, data, results) lives under $HOME by default.
NEED_GB=${NEED_GB:-15}
echo "== what the setup needs (approx.) =="
echo "  conda env (dspy, litellm, pandas, jupyter)  3-5 GB   (~/.conda/envs/papillon)"
echo "  conda + pip download caches (temporary)      2-4 GB   (clean after setup)"
echo "  Ollama model llama3.1:8b q4_K_M              ~5 GB    (~/ollama_models)"
echo "  dataset + gold responses + all run outputs   < 0.3 GB"
echo "  recommended free space                       >= ${NEED_GB} GB"
echo
echo "== your disk =="
echo "HOME=$HOME"; df -h "$HOME" | sed 's/^/  /'
echo; echo "== your quota (if the cluster sets one) =="
quota -s 2>/dev/null || echo "  (no per-user quota reported by 'quota'; ask the admin if unsure)"
echo; echo "== what you already use =="
du -sh "$HOME/.conda" "$HOME/ollama_models" "$HOME/.cache/pip" "$HOME" 2>/dev/null | sed 's/^/  /'
avail_gb=$(( $(df -Pk "$HOME" | awk 'NR==2{print $4}') / 1024 / 1024 ))
echo; echo "Free on this filesystem: ${avail_gb} GB"
if [ "$avail_gb" -ge "$NEED_GB" ]; then echo "OK: enough space."
else echo "WARNING: less than ${NEED_GB} GB free. Free space or ask for a quota increase before continuing."; fi
echo "(A per-user quota can be lower than the free space shown above, so check the quota lines too.)"
