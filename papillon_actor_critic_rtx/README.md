# Actor-Critic PAPILLON: cluster-ready (RTX PRO 6000 variant)

> **RTX variant:** `run_all.sh` defaults to `GPU=rtx` (partition `rtx6000-fullgpu`, `--gres=gpu:rtx_pro:1`, file `serve_hf_rtx.sbatch`, node gpunode1).
> This is the same GPU the `paper_opt` baseline ran on, so the comparison is like for like on hardware too.
> `GPU=h200 bash launch.sh` still works as a fallback (partition `h200-fullgpu`). Nothing else differs: same code, data, model, judge and metric.


**What it tests:** only the Prompt Creator stage differs from `paper_opt`.
The paper-optimized `prompt_creater` writes a draft; then up to 5 times a zero-shot *privacy critic* checks it and a zero-shot *reviser* rewrites it;
the final prompt goes to gpt-4o-mini and then through the same paper-optimized `info_aggregator`. Actor and critic are the same local Llama-3.1-8B.
Data, judge, metric and rows are the same as `paper_opt`, so the comparison against `results/paper_opt` (included) is paired and fair.

## What was changed from the original `part3` zip (everything else is untouched)
| | original (`part3`) | this bundle |
|---|---|---|
| where it runs | laptop + SSH tunnel | cluster master node, straight to the GPU node (`--local_host`), like your successful runs |
| server | vLLM, H200 partition | `serve_hf.py` on the RTX PRO 6000 node (`rtx6000-fullgpu`, `gpu:rtx_pro:1`), same sbatch/modules/env as job 1010, no account line |
| runner | `run_eval.ps1` (PowerShell) | `run_all.sh` / `launch.sh` (bash) |
| stop/resume | manual | no time limit, no auto-stop; you cancel it yourself when done; rerun the same command to resume |
| speed | 1 process | `SHARDS=2` workers in parallel on the one server (like your earlier parallel runs), then one final pass writes the summary |
| model | `~/papillon/models/Llama-3.1-8B-Instruct` | same folder reused from disk (the base model is never changed by fine-tuning) |
| code/data | | repo, data and paper prompts are byte-identical to your working clone; `paper_opt` results included |

## Run it (cluster master node), after the two privacy-class pipelines have finished
```bash
# upload + unzip this folder, then:
cd ~/papillon_actor_critic_rtx
squeue -u $USER                    # should be empty (no other papillon-serve job holding the GPU)
sinfo -p rtx6000-fullgpu           # node must be idle/mix, not down/drain
export OPENAI_API_KEY=your_aicredits_key

bash run_all.sh --check            # setup check only; submits nothing
LIMIT=6 bash run_all.sh            # smoke test: 6 rows -> results_smoke/  (read loop_details.csv, see below)
bash launch.sh                     # FULL RUN in the background (survives logout)
tail -f run_all.log                # follow it
python monitor_eval.py --systems paper_opt actor_critic     # progress + running scores
```

## Time and resume (no time limit)
- **Slower than the baseline:** each query now makes up to 5 critic calls and 4 revisions on the local model, on top of the normal draft and aggregation. I could not measure the real speed, so my estimate is **about 4 to 7 hours** with 2 workers. Time the smoke test (rows per minute) to refine it.
- **No time limit:** nothing stops the run automatically (no `MAX_HOURS`, no `timeout`, no Slurm `--time`). It ends when all rows are done; otherwise cancel it yourself (see below). If the cluster admin sets a partition-level max time, Slurm would still enforce that.
- **Resume = run the same command again** (`bash launch.sh`). Finished rows are never redone; failed rows are retried. Works after a manual stop, a crash, a logout or `scancel`.
- Stop by hand: `pkill -f run_all.sh` (stops the eval, cancels the GPU job, keeps the progress). This is how you cancel when done.
- `SHARDS=1 bash launch.sh` for a single worker; `SHARDS=3` for three. The GPU serves one request at a time, so more workers only help up to a point.

## Outputs (`results/actor_critic/`)
- `summary.json`: same fields as the baseline plus a `loop` block (mean critic checks, % approved, % revised, stop reasons, errors)
- `per_example.csv`, `loop_details.csv` (one row per actor↔critic iteration: candidate prompt, verdict, issues, instructions), `rows*.jsonl` (resumable checkpoints)
- `results/compare_actor_critic.txt`: paired comparison with `paper_opt`, written at the end. Rerun manually: `python compare_systems.py --results_dir results --baseline paper_opt --systems paper_opt actor_critic`
- logs: `run_all.log`, `eval_actor_critic_s0.log`, `eval_actor_critic_s1.log`, `eval_actor_critic.log` (final pass), `serve-<jobid>.out/.err`

## After the smoke test, check these in `results_smoke/actor_critic/`
- `summary.json` → `loop.stop_reason_counts`: `critic_error` / `critic_or_reviser_errors` above 0 means the 8B critic's output could not be parsed (that row keeps its last prompt). Many `max_loops` means the critic is rarely satisfied.
- `loop_details.csv`: do the candidate prompts get shorter on PII after a revision? Does `critic_satisfied` look sensible?

## Reading the final result
A gain counts only if the comparison says "CI excludes 0". For leakage a negative difference is better. Also look at `mean_output_chars`: the judge (gpt-4o-mini) tends to favour longer answers. The critic is the same 8B model as the actor, so shared blind spots are expected.
