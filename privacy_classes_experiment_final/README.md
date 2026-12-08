# Privacy-class experiment on PAPILLON: final, cluster-ready

**Question:** if the Prompt Creator is told which *classes* of information to remove, how do quality and leakage move?
Only the Prompt Creator's instruction text changes (`privacy_levels.py`). Everything else is the same as your finished `paper_opt` run.

| system | Prompt Creator removes | keeps as written |
|---|---|---|
| `paper_opt` (already done, included in `results/paper_opt`) | everything (paper's optimised prompt) | nothing specific |
| **`rm_high`** | HIGH only | MEDIUM + LOW |
| **`rm_med_high`** | HIGH + MEDIUM | LOW |

Aggregator = the paper's optimised one (`AGG=paper_opt`, default), so the **only** difference from `paper_opt` is the Prompt Creator instruction.
`AGG=zeroshot` switches to the un-optimised Aggregator (then it is no longer comparable with `paper_opt`).

## Identical to the successful setup
| | successful run | this bundle |
|---|---|---|
| GPU | RTX PRO 6000 (gpunode1), `rtx6000-fullgpu`, `gpu:rtx_pro:1` (the H200 node crashed with the cuDNN error) | same |
| server | `serve_hf.py` (HF transformers, cuDNN-SDPA off), port 8000, 8 CPU, 64 GB | same file, same sbatch (only `--time` is set by the script) |
| modules/env | `anaconda3-2025-12-2`, `cuda-13.0`, conda env `pytorch` | same |
| eval | run on the master node, straight to the GPU node (`--local_host <node>`), `nohup`, python 3.9 `.venv-eval`, dspy 2.5.35 | same (reuses `~/papillon_project/.venv-eval` if it exists) |
| model | `~/papillon/models/Llama-3.1-8B-Instruct` served as `llama31-8b-base` | same folder, reused from disk (nothing to copy; `--check` verifies the weights are complete). Fine-tuning never changes it: LoRA training only wrote `runs/sft_v1/adapter`. |
| judge/remote | `openai/gpt-4o-mini` via `https://aicredits.in/v1` | same |
| data/code | `PUPA_TNB.csv`, PAPILLON main repo | byte-identical (checked) |
| resume | rows checkpointed in `results/<system>/rows.jsonl`, failed rows retried | same |

No vLLM, no SSH tunnel, no Slurm account line.

## Run it (on the cluster master node)
```bash
# 1. copy this folder to the cluster, e.g. scp -r privacy_classes_experiment_final USER@10.100.71.161:~/
cd ~/privacy_classes_experiment_final
export OPENAI_API_KEY=your_aicredits_key

bash run_all.sh --check            # setup check only (venv, model, key, partition); submits nothing
LIMIT=5 bash run_all.sh            # optional smoke test: 5 rows per pipeline -> results_smoke/  (~10-15 min)
bash launch.sh                     # FULL RUN in the background (survives logout)
tail -f run_all.log                # follow it
python monitor_eval.py --systems paper_opt rm_high rm_med_high     # progress + running metrics (read-only)
```
`bash launch.sh rm_high` or `bash launch.sh rm_med_high` runs one pipeline only.

## Automatic stop and resume
- `MAX_HOURS=6` (default): the eval clock starts when the model server is ready. After 6 h the eval is stopped and the GPU job is cancelled automatically. Change with `MAX_HOURS=5 bash launch.sh`.
- The GPU job also has its own Slurm time limit (6 h 30 min), so it can never run on forever, even if the script dies.
- **Resume = run the same command again.** Finished rows are never redone; interrupted/failed rows are redone. This works after the 6 h stop, a crash, a logout or `scancel`.
- Stop by hand: `pkill -f run_all.sh` (it stops the eval and cancels the GPU job; progress is kept).
- The two pipelines run **in parallel by default** on the one server (as your earlier runs did): expect about 2.5 to 3 h in total, well inside the 6 h cap. For one after the other use `PARALLEL=0 bash launch.sh`.
- Cost: about $0.2 to $0.5 per pipeline.

## Outputs
- `results/rm_high/`, `results/rm_med_high/`: `summary.json` (paper metrics, 95% CIs), `per_example.csv`, `rows.jsonl`.
- `results/analysis/` (written automatically at the end, or run `python tradeoff_analysis.py --results_dir results --out_dir results/analysis`): table, report and plot, with paired differences of each pipeline against `paper_opt` on the same rows.
- `eval_<system>.log`, `run_all.log`, `serve-<jobid>.out/.err`: logs.
- `prompts_preview.md`: the exact messages the model receives for each pipeline (generated offline).

## Caveats
1. Leakage is the paper's string-presence metric over annotated PII units; it does not separate the classes. `rm_high` keeps companies and places, which the metric counts as leaks, so it leaks by design.
2. An 8B model can misclassify or ignore a rule; read a sample of `papillon_prompt` in each `per_example.csv`.
3. The judge may favour longer answers; the table reports output length.
4. CIs cover sampling noise over 236 queries, not judge variability. Temperature 0 locally, so reruns match.
