# PAPILLON on ASQ-PHI: DAU Tyrone HPC cluster edition

Privacy-conscious delegation for clinical queries: a trusted local model (Llama-3.1-8B via Ollama) rewrites each query into a
PHI-free prompt, an untrusted remote model (gpt-5-nano via AICredits) answers it, and the local model aggregates the result.
Systems compared: `oracle_redaction`, `papillon_static`, `local_only`. Gold responses are generated **by gpt-5-nano in code**
and stored with provenance in `data/gold_responses.jsonl`.

## Contents
```
papillon_asq_phi.ipynb      the whole experiment (also executed headlessly by Slurm)
requirements.txt            pinned versions (Python 3.12)
scripts/
  00_check_space.sh         disk-space / quota check (run first)
  00_setup_env.sh           create conda env "papillon" (once, on master)
  00_check_cluster.sh       shows your Slurm account/partitions and tests internet from a compute node
  01_prefetch.sh            download dataset + pull the Ollama model into ~/ollama_models (once, on master)
  submit.sh                 submit a preset: smoke | pilot | full   (single-node mode)
  02_run.sbatch             the Slurm job used by submit.sh
  03_ollama_server.sbatch   SPLIT MODE: serve the local model on a GPU node
  04_run_on_master.sh       SPLIT MODE: run the driver on the master node
  estimate.py               call-count / time / cost estimator
```

## Cluster facts this setup relies on (from the cluster manual)
| Item | Value used |
|---|---|
| Login | `ssh <user>@<master-node-ip>` (manual's example: 10.100.71.161) |
| Modules | `anaconda3-2025-12-2`, `ollama` (no vLLM module is listed) |
| Conda init | `/apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh` |
| Slurm partitions / GRES | `rtx6000-mig` `gpu:1g.24gb:1` (default) · `rtx6000-fullgpu` `gpu:rtx_pro:1` · `h200-fullgpu` `gpu:h200:1` · `h200-mig` `gpu:1g.18gb:1` |
| Account | the manual's samples use `faculty1`; **yours may differ** (`00_check_cluster.sh` lists it) |
| Storage | `/home` (97 TB, shared) holds the models, data and results |

The local model is small (Llama-3.1-8B q4, ~5 GB), so the default is a 24 GB MIG slice of the RTX PRO 6000 and the big GPUs stay free for other users.
Switch with `scripts/submit.sh pilot rtx6000-fullgpu` if you want more local throughput.

## Quick start
```bash
# 0. copy the zip to the master node and unpack
scp papillon_asq_phi_dau_cluster.zip <user>@<master-ip>:~/   &&   ssh <user>@<master-ip>
unzip papillon_asq_phi_dau_cluster.zip && cd papillon_asq_phi

# 1. one-time setup (master node)
bash scripts/00_check_space.sh                                         # FIRST: confirms ~15 GB free (env ~5, model ~5, caches)
bash scripts/00_setup_env.sh
install -m 600 /dev/null ~/.aicredits_key && nano ~/.aicredits_key      # paste the API key, save
ACCOUNT=<your_account> bash scripts/00_check_cluster.sh                 # note account + whether compute nodes have internet
bash scripts/01_prefetch.sh                                             # dataset + model, once

# 2. run (single-node mode: needs internet from compute nodes)
export ACCOUNT=<your_account>
scripts/submit.sh smoke        # ~7 min   -> verify everything works, read runs/smoke/
scripts/submit.sh pilot        # ~20 min
scripts/submit.sh full         # ~1-2.5 h -> the real run (tag "main")
squeue -u $USER ; tail -f logs/papillon-asq-*.out
```
Generate gold **once**: the first run creates `data/gold_responses.jsonl` (only missing items are ever requested). After the full run
has produced all gold, use `GENERATE_GOLD=0 scripts/submit.sh ...` to guarantee no further gold API calls.

**If compute nodes have no internet (split mode):**
```bash
sbatch --account=<acct> scripts/03_ollama_server.sbatch          # wait until logs/ollama_endpoint.txt exists
EVAL_N=200 NEG_N=50 RUN_TAG=pilot nohup bash scripts/04_run_on_master.sh > logs/driver.out 2>&1 &
```

## Resume / re-run
Every finished example is appended to `runs/<tag>/<system>.jsonl`. Resubmitting the same preset skips finished work and retries errors.
Use a new `RUN_TAG` for a fresh experiment. Smaller presets are prefixes of larger ones, so gold and results are reused.

## Compute time and cost (ESTIMATES, not measured on this cluster)
Produced by `python scripts/estimate.py` with 16 workers; assumptions: remote answer call 6 s, judge call 3 s, local aggregate
throughput 500 tok/s on a MIG slice (1200 tok/s on a full GPU), gpt-5-nano at $0.05 / $0.40 per M input / output tokens.

| Preset | PHI + neg. queries | Remote calls | Wall time (MIG slice) | Wall time (full GPU) | API cost |
|---|---|---|---|---|---|
| smoke | 20 + 10 | ~280 | ~7 min | ~6 min | ~$0.06 |
| pilot | 200 + 50 | ~2,500 | ~19 min | ~15 min | ~$0.5 |
| full  | 832 + 219 | ~10,500 | ~65 min | ~48 min | ~$2 |

The remote API is the main bottleneck, not the GPUs. Plan for up to 2x these times if API latency or rate limits are worse.
Re-estimate from your smoke run: the `latency_s` column in `runs/smoke/*.jsonl` gives real per-example times.
Cost depends on AICredits' actual per-token pricing; check it and pass `--price-in/--price-out` to `estimate.py`.

## Outputs (`runs/<tag>/`)
`summary.csv`, `paired_differences.csv`, `papillon_leak_by_type.csv`, `token_usage.csv`, `all_rows.csv`, per-system `*.jsonl`,
`manifest.json` (dataset hash, seeds, models, library versions, prompt hashes, gold stats) and `executed.ipynb` (the notebook with all outputs).
Archive `data/gold_responses.jsonl` together with these: gpt-5-nano has no seed control, so regenerated gold will differ.

## Honest caveats
* The Slurm/Ollama scripts were syntax-checked but **not run on your cluster**. The notebook logic was tested end-to-end with mocked models.
  Expect to adjust one thing on the first smoke run (account name, `--time` limit, or the Ollama module's behaviour).
* The manual says `h200-mig` is "up to 16 GB" but lists the GRES as `1g.18gb`; the scripts use the GRES string from the manual.
* No `--time` limit is shown in the manual; scripts request 12 h. Lower it if the partition rejects the job.
* Dataset licensing: the ASQ-PHI file is downloaded from its GitHub repo rather than bundled; check the repo's license before redistributing it.
* The data is synthetic. Real PHI sent to a third-party API needs a HIPAA BAA, and this pipeline gives no formal privacy guarantee.
