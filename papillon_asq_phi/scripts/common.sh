# Sourced by the other scripts. Paths/module names are taken from the DAU Tyrone cluster manual.
CONDA_SH=/apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
CONDA_ENV=${CONDA_ENV:-papillon}

load_env() {
  module purge
  module load anaconda3-2025-12-2
  source "$CONDA_SH"
  conda activate "$CONDA_ENV"
}

# Key from the environment, else from ~/.aicredits_key (create it with: install -m 600 /dev/null ~/.aicredits_key)
load_key() {
  if [ -z "${AICREDITS_API_KEY:-}" ] && [ -f "$HOME/.aicredits_key" ]; then
    export AICREDITS_API_KEY="$(tr -d '[:space:]' < "$HOME/.aicredits_key")"
  fi
  [ -n "${AICREDITS_API_KEY:-}" ] || { echo "ERROR: no AICREDITS_API_KEY and no ~/.aicredits_key" >&2; exit 1; }
}

# Local-model defaults (same model/quantization as the notebook default)
export LOCAL_MODEL=${LOCAL_MODEL:-openai/llama3.1:8b-instruct-q4_K_M}
OLLAMA_TAG=${LOCAL_MODEL#openai/}
export OLLAMA_MODELS=${OLLAMA_MODELS:-$HOME/ollama_models}   # shared /home -> model is pulled once, reused by every node

start_ollama() {   # usage: start_ollama <host:port>
  export OLLAMA_HOST=$1
  export OLLAMA_NUM_PARALLEL=${OLLAMA_NUM_PARALLEL:-8}
  export OLLAMA_MAX_LOADED_MODELS=1
  export OLLAMA_CONTEXT_LENGTH=${OLLAMA_CONTEXT_LENGTH:-8192}
  mkdir -p "$OLLAMA_MODELS" logs
  ollama serve > "logs/ollama_${SLURM_JOB_ID:-local}.log" 2>&1 &
  OLLAMA_PID=$!
  local probe=${1/0.0.0.0/127.0.0.1}
  for _ in $(seq 1 90); do curl -s "http://$probe/api/tags" >/dev/null 2>&1 && break; sleep 2; done
  curl -s "http://$probe/api/tags" >/dev/null || { echo "ERROR: ollama did not start (see logs/)" >&2; exit 1; }
  if [[ "$(ollama list)" != *"${OLLAMA_TAG}"* ]]; then
    echo "Pulling $OLLAMA_TAG (needs internet from this node; otherwise run scripts/01_prefetch.sh on the master node first)"
    ollama pull "$OLLAMA_TAG"
  fi
  # warm-up so the first real requests don't pay the model-load cost
  curl -s "http://$probe/api/generate" -d "{\"model\":\"$OLLAMA_TAG\",\"prompt\":\"hi\",\"stream\":false}" >/dev/null || true
}

run_notebook() {   # headless execution; executed copy (with all outputs) is saved next to the results
  mkdir -p "runs/${RUN_TAG}"
  jupyter nbconvert --to notebook --execute papillon_asq_phi.ipynb \
      --output-dir "runs/${RUN_TAG}" --output executed.ipynb \
      --ExecutePreprocessor.timeout=-1
}
