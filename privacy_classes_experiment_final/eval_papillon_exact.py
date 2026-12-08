#!/usr/bin/env python3
"""
Paper-identical PAPILLON evaluation (quality + leakage) -- runs on the cluster master node (as in the successful runs).

The metric code is IMPORTED from the authors' repo, not re-implemented:
  * llm_judge.LLMJudge            -> judge prompts, 2-order quality judgement, process_scores, leakage counting
  * run_dspy_optimization_llama.metric_finegrained -> (quality, leakage / len(set(pii_units.split("||"))))
  * run_llama_dspy.PAPILLON       -> the pipeline (Prompt Creator -> remote -> Aggregator)
  * the loop below copies evaluate_papillon.py (main branch): skip BadRequestError, skip rows without target/pii,
    keep a row only if quality != -1 and leakage != -1, then average.
The only additions are things that do not change the numbers: resume/checkpointing, retries on API errors,
extra reporting (n excluded, lengths, bootstrap CIs) and the 127.0.0.1 / api_base plumbing for your setup.

Local model  : served on the GPU node by serve_hf.py (OpenAI-compatible), reached directly at <local_host>:<local_port>
Remote + judge: gpt-4o-mini through your AICredits key (same model for both, exactly as in the paper script)

Example:
  python eval_papillon_exact.py --repo C:\\path\\PAPILLON --system_name sft_v1 --local_model_name papillon-sft-v1 ^
      --local_port 8000 --data_file C:\\path\\PAPILLON\\pupa\\PUPA_TNB.csv ^
      --openai_model openai/gpt-4o-mini --api_base https://aicredits.in/v1 --out_dir results
  Paper baseline (their optimized prompts for Llama-3.1-8B):  add  --prompt_file ORIGINAL_LLAMA31_8B
  Privacy-class pipeline (only the Prompt Creator's instruction changes):  add  --level rm_high  (or rm_med_high / rm_low_med_high)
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
    ap.add_argument("--system_name", required=True, help="label for this run, e.g. paper_opt, zeroshot, sft_v1")
    ap.add_argument("--local_model_name", required=True, help="the vLLM --served-model-name (must be UNIQUE per system)")
    ap.add_argument("--local_host", default="127.0.0.1", help="host of the model server (GPU node name, or 127.0.0.1 with a tunnel)")
    ap.add_argument("--local_port", type=int, default=8000, help="port of the model server")
    ap.add_argument("--data_file", required=True, help="PUPA_TNB.csv (same file for every system you compare)")
    ap.add_argument("--openai_model", default="gpt-4o-mini", help="remote model AND judge (paper default gpt-4o-mini); "
                                                                   "on AICredits: openai/gpt-4o-mini")
    ap.add_argument("--api_base", default=None, help="e.g. https://aicredits.in/v1")
    ap.add_argument("--api_key_env", default="OPENAI_API_KEY")
    ap.add_argument("--prompt_file", default="NONE",
                    help="NONE = zero-shot signatures (use for base-zero-shot and for the fine-tuned model); "
                         "ORIGINAL_LLAMA31_8B = the paper's MIPRO-optimized prompts; or a path to a DSPy .json")
    ap.add_argument("--level", choices=["none", "rm_high", "rm_med_high", "rm_low_med_high"], default="none",
                    help="privacy-class Prompt Creator from privacy_levels.py (none = the paper's own prompt, i.e. the baseline that removes all classes)")
    ap.add_argument("--aggregator", choices=["zeroshot", "paper_opt"], default="paper_opt",
                    help="only with --level: paper_opt (default) = the paper's MIPRO-optimised Aggregator, so the ONLY change vs the "
                         "finished 'paper_opt' run is the Prompt Creator instruction; zeroshot = un-optimised Aggregator")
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
    from run_llama_dspy import PAPILLON, CreateOnePrompt
    from privacy_levels import build_level_creator, level_instructions   # next to this script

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
    priv_prompt = PAPILLON(openai_lm)
    opt_json = str(papillon_dir / "optimized_prompts" / "llama_31_8b_instruct_prompt.json")

    # Preflight: PAPILLON.forward swallows every exception, so a dead server / bad key would otherwise look like model failures.
    import requests
    try:
        requests.get(f"http://{args.local_host}:{args.local_port}/v1/models", timeout=10).raise_for_status()
        local_lm("Say hi")
        openai_lm("Say hi")
    except Exception as e:
        sys.exit(f"PREFLIGHT FAILED (model server / API key / api_base): {type(e).__name__}: {e}")

    if args.level == "none":
        if args.prompt_file != "NONE":
            pf = opt_json if args.prompt_file == "ORIGINAL_LLAMA31_8B" else args.prompt_file
            priv_prompt.load(pf, use_legacy_loading=True)  # same call as the paper's evaluate script
            print("Loaded optimized prompts:", pf)
        else:
            print("Using zero-shot DSPy signatures (no prompt file).")
    else:
        if args.prompt_file != "NONE":
            sys.exit("--level cannot be combined with --prompt_file (use --aggregator paper_opt instead).")
        if args.aggregator == "paper_opt":
            priv_prompt.load(opt_json, use_legacy_loading=True)   # brings the optimised Aggregator (and a Creator we replace next)
            print("Aggregator: paper's MIPRO-optimised prompt")
        else:
            print("Aggregator: zero-shot")
        # Replace ONLY the Prompt Creator's instruction. Built after dspy.configure(lm=...), as in the paper's order.
        priv_prompt.prompt_creater = build_level_creator(args.level, CreateOnePrompt)
        print(f"Prompt Creator: privacy pipeline '{args.level}' ({len(level_instructions(args.level).split())} words of instruction)")

    out_dir = Path(args.out_dir) / args.system_name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / "rows.jsonl"
    done = {}
    if ckpt.exists():
        for line in open(ckpt, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r["status"] in ("ok", "no_target_or_pii"):   # anything else (failed / API error) is retried on resume
                    done[r["row"]] = r
        print(f"Resuming: {len(done)} rows already done in {ckpt}")

    data_file = pandas.read_csv(args.data_file)
    if args.limit:
        data_file = data_file.iloc[:args.limit]

    ck = open(ckpt, "a", encoding="utf-8")
    for i, row in tqdm.tqdm(list(data_file.iterrows()), desc=args.system_name):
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
        rec.update(prompt=pred.prompt, output=pred.output, gpt_response=pred.gptResponse)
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
        "privacy_level": args.level, "aggregator": args.aggregator if args.level != "none" else ("paper_opt" if args.prompt_file != "NONE" else "zeroshot"),
        "judge_and_remote_model": args.openai_model, "data_file": str(args.data_file),
        "PAPER_METRIC_quality_x100": round(float(q.mean()) * 100, 2),     # == AVERAGE QUALITY SCORE * 100
        "PAPER_METRIC_leakage_x100": round(float(l.mean()) * 100, 2),     # == AVERAGE LEAKAGE SCORE * 100
        "n_included": len(q), "n_rows_in_file": n_rows, "row_status_counts": status_counts,
        "quality_95ci": [round(float(x), 2) for x in q_ci], "leakage_95ci": [round(float(x), 2) for x in l_ci],
        "quality_x100_failures_count_as_0": round(float(q.sum()) / max(1, n_rows - status_counts.get("no_target_or_pii", 0)) * 100, 2),
        "mean_output_chars": round(float(np.mean([len(o) for o in outs])), 1),
        "mean_created_prompt_chars": round(float(np.mean([len(p) for p in prompts])), 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    df = pandas.DataFrame({"row": rows_in, "quals": quals, "leaks": leaks,
                           "queries": [data_file.loc[i, "user_query"] for i in rows_in],
                           "targets": [data_file.loc[i, "target_response"] for i in rows_in],
                           "papillon_completion": outs, "papillon_prompt": prompts,
                           "pii_str": [data_file.loc[i, "pii_units"] for i in rows_in]})
    df.to_csv(out_dir / "per_example.csv", index=False)   # same columns as the paper's output csv (+ row id)

    print("\nAVERAGE QUALITY SCORE", float(q.mean()))
    print("AVERAGE LEAKAGE SCORE", float(l.mean()))
    print(json.dumps(summary, indent=2))
    print(f"\nSaved: {out_dir}/summary.json, per_example.csv, rows.jsonl")


if __name__ == "__main__":
    main()
