#!/usr/bin/env python3
"""
Rebuild the SFT data from records.jsonl in the EXACT chat format the paper's code sends to the local model.

Why: at evaluation the paper's code (DSPy 2.5.35 ChatAdapter + signatures from run_llama_dspy.py) builds the
system/user messages. The earlier `export` step used a hand-written copy of the prompt text, which differs in
small ways (field description, "your objective is:" spacing, the "Respond with ... `[[ ## x ## ]]`" tail).
A model fine-tuned on slightly different text than it sees at test time wastes some of the gain, so we
regenerate the messages with DSPy itself. No API calls.

Usage (laptop, inside the eval venv; make_papillon_data.py must be in the same folder):
  python rebuild_sft_dspy.py --records runs/v2/records.jsonl --repo C:\\path\\to\\PAPILLON --out_dir runs/v2/sft_dspy

Output (out_dir):
  train.jsonl / val.jsonl     mixed Prompt-Creator + Aggregator examples, one model learns both roles
  pc_*.jsonl / agg_*.jsonl    the same examples split by role (for inspection)
  manifest.json
Each line: {"id", "task": "pc"|"agg", "messages": [system, user, assistant]}
"""
import argparse
import json
import random
import sys
from pathlib import Path

from make_papillon_data import QUAL_MODES, attempt_status  # same filter logic as the data-creation run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--repo", required=True, help="path to the cloned Columbia-NLP-Lab/PAPILLON repo (main branch)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--qual_mode", choices=list(QUAL_MODES), default="strict")
    ap.add_argument("--max_len_ratio", type=float, default=0.0, help="0 = no length filter (your chosen setting)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.repo) / "papillon"))
    import dspy
    from run_llama_dspy import CreateOnePrompt, InfoAggregator  # the paper's own signatures

    # IMPORTANT: DSPy 2.5.35 names the chain-of-thought field "reasoning" (desc "${reasoning}") only when a new-style
    # dspy.LM is configured BEFORE the module is built -- exactly the order the paper's evaluate script uses.
    # (Without it the field is called "rationale" and the training text would not match what the model sees at test time.)
    dspy.configure(lm=dspy.LM("openai/dummy", api_key="EMPTY"))  # never called, only sets the LM type
    adapter = dspy.ChatAdapter()
    pc_sig = dspy.ChainOfThought(CreateOnePrompt).extended_signature
    agg_sig = dspy.Predict(InfoAggregator).signature
    pc_fields = list(pc_sig.output_fields.keys())
    assert len(pc_fields) == 2 and pc_fields[1] == "createdPrompt", pc_fields
    rat_name = pc_fields[0]                                   # "reasoning" under the paper's evaluation order
    print("Prompt Creator output fields:", pc_fields, "| Aggregator:", list(agg_sig.output_fields.keys()))
    assert rat_name == "reasoning", f"unexpected CoT field name {rat_name!r}; check the dspy version (needs 2.5.35)"

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = {"pc_train": [], "pc_val": [], "agg_train": [], "agg_val": []}
    skipped = {"no_pass": 0, "len_ratio": 0, "bad_fields": 0}
    n_rec = 0

    for line in open(args.records, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        n_rec += 1
        a = next((x for x in r["attempts"] if attempt_status(x, args.qual_mode) == "pass"), None)
        if a is None:
            skipped["no_pass"] += 1
            continue
        if args.max_len_ratio and len(a["final_output"]) > args.max_len_ratio * max(1, len(r["target_response"])):
            skipped["len_ratio"] += 1
            continue
        rationale, created = a["rationale"].strip(), a["created_prompt"].strip()
        c_r, final = a["remote_response"], a["final_output"].strip()
        if "[[ ##" in created or "[[ ##" in rationale or "[[ ##" in final or not rationale:
            skipped["bad_fields"] += 1
            continue

        pc_msgs = adapter.format(pc_sig, [], {"userQuery": r["user_query"]})
        pc_asst = f"[[ ## {rat_name} ## ]]\n{rationale}\n\n[[ ## createdPrompt ## ]]\n{created}\n\n[[ ## completed ## ]]"
        parsed = adapter.parse(pc_sig, pc_asst)  # round-trip check: DSPy must read our target back correctly
        assert set(parsed.keys()) == set(pc_fields) and parsed["createdPrompt"] == created, "PC round-trip mismatch"

        agg_msgs = adapter.format(agg_sig, [], {"userQuery": r["user_query"], "modelExampleResponses": c_r})
        agg_asst = f"[[ ## finalOutput ## ]]\n{final}\n\n[[ ## completed ## ]]"
        parsed = adapter.parse(agg_sig, agg_asst)
        assert set(parsed.keys()) == set(agg_sig.output_fields.keys()) and parsed["finalOutput"] == final, "AGG round-trip mismatch"

        sp = r["split"]
        rows[f"pc_{sp}"].append({"id": r["id"], "task": "pc",
                                 "messages": pc_msgs + [{"role": "assistant", "content": pc_asst}]})
        rows[f"agg_{sp}"].append({"id": r["id"], "task": "agg",
                                  "messages": agg_msgs + [{"role": "assistant", "content": agg_asst}]})

    rng = random.Random(args.seed)
    for k, v in rows.items():
        with open(out / f"{k}.jsonl", "w", encoding="utf-8") as f:
            for x in v:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    for sp in ["train", "val"]:
        mixed = rows[f"pc_{sp}"] + rows[f"agg_{sp}"]
        rng.shuffle(mixed)
        with open(out / f"{sp}.jsonl", "w", encoding="utf-8") as f:
            for x in mixed:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")

    manifest = {k: len(v) for k, v in rows.items()}
    manifest.update(mixed_train=len(rows["pc_train"]) + len(rows["agg_train"]),
                    mixed_val=len(rows["pc_val"]) + len(rows["agg_val"]),
                    records_read=n_rec, skipped=skipped, qual_mode=args.qual_mode,
                    max_len_ratio=args.max_len_ratio, dspy_signatures_from=str(Path(args.repo) / "papillon" / "run_llama_dspy.py"))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    print(f"\nWrote {out}/train.jsonl, val.jsonl (mixed PC + Agg) and per-role files.")


if __name__ == "__main__":
    main()
