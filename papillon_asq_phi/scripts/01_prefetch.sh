#!/bin/bash
# Run ONCE on the master node (needs internet): downloads the dataset and pulls the local model into
# $OLLAMA_MODELS (default ~/ollama_models on the shared /home), so GPU jobs never need to download anything.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
mkdir -p data logs
echo "dataset: $(grep -c '===QUERY===' data/synthetic_clinical_queries.txt) queries, sha256 $(sha256sum data/synthetic_clinical_queries.txt | cut -c1-16)..."
module purge; export PATH=$HOME/opt/ollama/bin:$PATH
export OLLAMA_MODELS OLLAMA_HOST=127.0.0.1:11500     # temporary server, alternate port, pull only (no GPU needed)
ollama serve > logs/ollama_prefetch.log 2>&1 &
PID=$!; trap 'kill $PID 2>/dev/null || true' EXIT
for _ in $(seq 1 60); do curl -s http://127.0.0.1:11500/api/tags >/dev/null && break; sleep 2; done
ollama pull "$OLLAMA_TAG"
ollama list
