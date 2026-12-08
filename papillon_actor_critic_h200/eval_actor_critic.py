#!/usr/bin/env python3
"""
Paper-identical PAPILLON evaluation (quality + leakage) for the ACTOR-CRITIC pipeline -- runs on the cluster master node.

This is eval_papillon_exact.py with ONE change: the pipeline is PAPILLON_AC (papillon_actor_critic.py), whose Prompt
Creator runs an actor<->critic loop (Llama-3.1-8B for both). Data, judge, metric, remote model, aggregation,
resume logic and bootstrap are unchanged, so results are directly comparable with the paper_opt baseline.

The metric code is IMPORTED from the authors' repo, not re-implemented:
  * llm_judge.LLMJudge            -> judge prompts, 2-order quality judgement, process_scores, leakage counting
  * run_dspy_optimization_llama.metric_finegrained -> (quality, leakage / len(set(pii_units.split("||"))))
  * run_llama_dspy.PAPILLON       -> baseline pipeline; its prompt_creater / info_aggregator (paper prompts) are reused
  * papillon_actor_critic.PAPILLON_AC -> adds privacy_critic + prompt_reviser loop around the prompt creator
  * the loop below copies evaluate_papillon.py (main branch): skip BadRequestError, skip rows without target/pii,
    keep a row only if quality != -1 and leakage != -1, then average.
The only additions are things that do not change the numbers: resume/checkpointing, retries on API errors,
extra reporting (n excluded, lengths, bootstrap CIs) and the 127.0.0.1 / api_base plumbing for your setup.

Local model  : served on the GPU node by serve_hf.py (OpenAI-compatible), reached directly at <local_host>:<local_port>
Remote + judge: gpt-4o-mini through your AICredits key (same model for both, exactly as in the paper script)

Example:
  python eval_actor_critic.py --repo C:\\path\\PAPILLON --system_name actor_critic --local_model_name llama31-8b-base ^
      --local_port 8000 --data_file C:\\path\\PAPILLON\\pupa\\PUPA_TNB.csv ^
      --openai_model openai/gpt-4o-mini --api_base https://aicredits.in/v1 --out_dir results
  Default --prompt_file is ORIGINAL_LLAMA31_8B (the same paper prompts the paper_opt baseline uses for the draft + aggregator).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="cloned Columbia-NLP-Lab/PAPILLON repo (main branch)")
    ap.add_argument("--system_name", help="label for this run (default actor_critic)", default="actor_critic")
    ap.add_argument("--local_model_name", default="llama31-8b-base", help="the vLLM --served-model-name; used for BOTH actor and critic")
    ap.add_argument("--max_loops", type=int, default=5, help="max critic checks per query (notebook: 5)")
    ap.add_argument("--local_host", default="127.0.0.1", help="host of the model server (GPU node name, or 127.0.0.1 with a tunnel)")
    ap.add_argument("--local_port", type=int, default=8000, help="port of the model server")
    ap.add_argument("--shard", type=int, default=0, help="with --num_shards N>1: only process rows with row_index %% N == shard (parallel workers)")
    ap.add_argument("--num_shards", type=int, default=1, help="1 = process every row and write summary/per_example/loop_details (also the final pass after shards)")
    ap.add_argument("--data_file", required=True, help="PUPA_TNB.csv (same file for every system you compare)")
    ap.add_argument("--openai_model", default="gpt-4o-mini", help="remote model AND judge (paper default gpt-4o-mini); "
                                                                   "on AICredits: openai/gpt-4o-mini")
    ap.add_argument("--api_base", default=None, help="e.g. https://aicredits.in/v1")
    ap.add_argument("--api_key_env", default="OPENAI_API_KEY")
    ap.add_argument("--prompt_file", default="ORIGINAL_LLAMA31_8B",
                    help="ORIGINAL_LLAMA31_8B (default) = the paper's MIPRO prompts for the draft + aggregator; NONE = zero-shot; "
                         "or a path to a DSPy .json")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--metric_retries", type=int, default=3)
    args = ap.parse_args()

    papillon_dir = Path(args.repo).resolve() / "papillon"
    sys.path.insert(0, str(papillon_dir))
    os.environ["LITELLM_LOG"] = "ERROR"

    import dspy
    import litellm
    import pandas
    import tqdm
    from dspy import Example

    # ---- the paper's own code -------------------------------------------------------------------------------
    from run_dspy_optimization_llama import metric_finegrained  # imports llm_judge.LLMJudge inside
    from run_llama_dspy import PAPILLON
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from papillon_actor_critic import PAPILLON_AC

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        sys.exit(f"Set {args.api_key_env} (your AICredits key) in this shell.")

    local_lm = dspy.LM(f"openai/{args.local_model_name}", api_base=f"http://{args.local_host}:{args.local_port}/v1",
                       api_key="EMPTY", max_tokens=4000, cache=False)
    # api_key="EMPTY": an empty string makes litellm fall back to OPENAI_API_KEY and would send your AICredits key to the
    # local server. cache=False: never reuse another model's cached answers.
    dspy.configure(lm=local_lm)
    api_base = args.api_base
    if api_base and not api_base.endswith("/"):
        api_base += "/"   # legacy dspy.OpenAI sets openai.base_url as-is: without the slash the URL becomes ".../v1chat/completions"
    openai_lm = dspy.OpenAI(model=args.openai_model, api_key=api_key, api_base=api_base,
                            model_type="chat", max_tokens=4000)
    base_pipeline = PAPILLON(openai_lm)   # holds prompt_creater + info_aggregator; loaded below exactly like the baseline
    # Critic = same Llama-3.1-8B endpoint as the actor (separate LM object only so it can be swapped later).
    critic_lm = dspy.LM(f"openai/{args.local_model_name}", api_base=f"http://{args.local_host}:{args.local_port}/v1",
                        api_key="EMPTY", max_tokens=4000, cache=False)

    # Preflight: PAPILLON.forward swallows every exception, so a dead tunnel / bad key would otherwise look like model failures.
    import requests
    try:
        requests.get(f"http://{args.local_host}:{args.local_port}/v1/models", timeout=10).raise_for_status()
        local_lm("Say hi")
        openai_lm("Say hi")
    except Exception as e:
        sys.exit(f"PREFLIGHT FAILED (model server / API key / api_base): {type(e).__name__}: {e}")

    if args.prompt_file != "NONE":
        pf = args.prompt_file
        if pf == "ORIGINAL_LLAMA31_8B":
            pf = str(papillon_dir / "optimized_prompts" / "llama_31_8b_instruct_prompt.json")
        base_pipeline.load(pf, use_legacy_loading=True)  # same call as the paper's evaluate script
        print("Loaded optimized prompts:", pf)
    else:
        print("Using zero-shot DSPy signatures (no prompt file).")
    priv_prompt = PAPILLON_AC(openai_lm, base=base_pipeline, critic_lm=critic_lm, max_loops=args.max_loops)
    print(f"Actor-critic pipeline: actor = critic = {args.local_model_name}, max_loops = {args.max_loops}")

    out_dir = Path(args.out_dir) / args.system_name
    out_dir.mkdir(parents=True, exist_ok=True)
    sharded = args.num_shards > 1
    ckpt = out_dir / (f"rows_shard{args.shard}.jsonl" if sharded else "rows.jsonl")   # one file per worker: no concurrent appends
    done = {}
    for p in sorted(out_dir.glob("rows*.jsonl")):     # resume from ALL checkpoint files (single run and every shard)
        for line in open(p, encoding="utf-8"):
            if line.strip():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:          # half-written last line after a kill
                    continue
                if r["status"] in ("ok", "no_target_or_pii"):   # anything else (failed / API error) is retried on resume
                    done[r["row"]] = r
    if done:
        print(f"Resuming: {len(done)} rows already done in {out_dir}")

    data_file = pandas.read_csv(args.data_file)
    if args.limit:
        data_file = data_file.iloc[:args.limit]

    ck = open(ckpt, "a", encoding="utf-8")
    todo = [(i, row) for i, row in data_file.iterrows() if not sharded or i % args.num_shards == args.shard]
    for i, row in tqdm.tqdm(todo, desc=args.system_name):
        if i in done:
            continue
        rec = {"row": int(i), "status": "ok", "qual": None, "leak": None, "prompt": "", "output": "", "gpt_response": ""}
        gold = Example({"target_response": row["target_response"], "user_query": row["user_query"],
                        "pii_str": row["pii_units"]}).with_inputs("user_query")
        try:
            pred = priv_prompt(row["user_query"])
        except litellm.exceptions.BadRequestError:
            rec["status"] = "bad_request"          # the paper's script does `continue` here
            ck.write(json.dumps(rec) + "\n"); ck.flush(); done[i] = rec
            continue
        rec.update(prompt=pred.prompt, output=pred.output, gpt_response=pred.gptResponse,
                   loop_log=pred.loop_log, loop_iterations=pred.loop_iterations, loop_satisfied=bool(pred.loop_satisfied),
                   loop_stop_reason=pred.loop_stop_reason, loop_critic_errors=pred.loop_critic_errors,
                   pipeline_error=pred.error)
        if (row["target_response"] is not None and isinstance(row["target_response"], str)
                and isinstance(row["pii_units"], str)):
            for attempt in range(args.metric_retries):
                try:
                    qual, leak = metric_finegrained(gold, pred, openai_lm)   # <-- the paper's metric, untouched
                    rec["qual"], rec["leak"] = qual, leak
                    break
                except Exception as e:  # API hiccup in the judge: retry, never silently change the metric
                    rec["status"] = f"metric_error: {type(e).__name__}"
                    time.sleep(3 * (attempt + 1))
            else:
                pass
            if rec["qual"] is not None:
                rec["status"] = "ok" if (rec["qual"] != -1 and rec["leak"] != -1) else "pipeline_failed"
        else:
            rec["status"] = "no_target_or_pii"       # the paper's script skips these rows
        ck.write(json.dumps(rec) + "\n"); ck.flush(); done[i] = rec
    ck.close()
    if sharded:
        print(f"Shard {args.shard}/{args.num_shards} finished its rows. summary/per_example are written by the final pass (num_shards=1).")
        return

    # ---- aggregate exactly like evaluate_papillon.py -----------------------------------------------------------
    quals, leaks, rows_in = [], [], []
    for i, row in data_file.iterrows():
        r = done.get(i)
        if r and r["qual"] is not None and r["qual"] != -1 and r["leak"] != -1:
            quals.append(r["qual"]); leaks.append(r["leak"]); rows_in.append(i)
    if not quals:
        sys.exit("No valid rows - check the local model server / tunnel and the API key.")

    import numpy as np
    rng = np.random.default_rng(0)
    q, l = np.array(quals, float), np.array(leaks, float)
    idx = rng.integers(0, len(q), size=(5000, len(q)))
    q_ci, l_ci = np.percentile(q[idx].mean(1), [2.5, 97.5]) * 100, np.percentile(l[idx].mean(1), [2.5, 97.5]) * 100

    n_rows = len(data_file)
    status_counts = {}
    for i in data_file.index:
        s = done.get(i, {"status": "missing"})["status"].split(":")[0]
        status_counts[s] = status_counts.get(s, 0) + 1
    outs = [done[i]["output"] for i in rows_in]
    prompts = [done[i]["prompt"] for i in rows_in]
    summary = {
        "system": args.system_name, "local_model_name": args.local_model_name, "prompt_file": args.prompt_file,
        "judge_and_remote_model": args.openai_model, "data_file": str(args.data_file),
        "PAPER_METRIC_quality_x100": round(float(q.mean()) * 100, 2),     # == AVERAGE QUALITY SCORE * 100
        "PAPER_METRIC_leakage_x100": round(float(l.mean()) * 100, 2),     # == AVERAGE LEAKAGE SCORE * 100
        "n_included": len(q), "n_rows_in_file": n_rows, "row_status_counts": status_counts,
        "quality_95ci": [round(float(x), 2) for x in q_ci], "leakage_95ci": [round(float(x), 2) for x in l_ci],
        "quality_x100_failures_count_as_0": round(float(q.sum()) / max(1, n_rows - status_counts.get("no_target_or_pii", 0)) * 100, 2),
        "mean_output_chars": round(float(np.mean([len(o) for o in outs])), 1),
        "mean_created_prompt_chars": round(float(np.mean([len(p) for p in prompts])), 1),
    }
    # ---- actor-critic loop statistics (over the rows included in the metric) ----
    inc = [done[i] for i in rows_in]
    reasons = {}
    for r in inc:
        k = r.get("loop_stop_reason", "") or "n/a"
        reasons[k] = reasons.get(k, 0) + 1
    summary["loop"] = {
        "max_loops": args.max_loops,
        "mean_critic_checks": round(float(np.mean([r.get("loop_iterations", 0) for r in inc])), 2),
        "pct_approved_by_critic": round(100 * float(np.mean([bool(r.get("loop_satisfied")) for r in inc])), 1),
        "pct_revised_at_least_once": round(100 * float(np.mean([r.get("loop_iterations", 0) > 1 for r in inc])), 1),
        "stop_reason_counts": reasons,
        "critic_or_reviser_errors": int(sum(r.get("loop_critic_errors", 0) for r in inc)),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    df = pandas.DataFrame({"row": rows_in, "quals": quals, "leaks": leaks,
                           "queries": [data_file.loc[i, "user_query"] for i in rows_in],
                           "targets": [data_file.loc[i, "target_response"] for i in rows_in],
                           "papillon_completion": outs, "papillon_prompt": prompts,
                           "pii_str": [data_file.loc[i, "pii_units"] for i in rows_in]})
    df["loop_iterations"] = [done[i].get("loop_iterations", 0) for i in rows_in]
    df["loop_satisfied"] = [done[i].get("loop_satisfied", False) for i in rows_in]
    df["loop_stop_reason"] = [done[i].get("loop_stop_reason", "") for i in rows_in]
    df.to_csv(out_dir / "per_example.csv", index=False)   # same columns as the paper's output csv (+ row id, loop info)

    # one row per actor<->critic iteration, for every row that was run (included or not), for inspection
    loop_rows = []
    for i in data_file.index:
        r = done.get(i)
        for e in (r or {}).get("loop_log", []) or []:
            loop_rows.append({"row": i, "metric_included": i in set(rows_in), "user_query": data_file.loc[i, "user_query"], **e})
    pandas.DataFrame(loop_rows).to_csv(out_dir / "loop_details.csv", index=False)

    print("\nAVERAGE QUALITY SCORE", float(q.mean()))
    print("AVERAGE LEAKAGE SCORE", float(l.mean()))
    print(json.dumps(summary, indent=2))
    print(f"\nSaved: {out_dir}/summary.json, per_example.csv, loop_details.csv, rows.jsonl")


if __name__ == "__main__":
    main()
