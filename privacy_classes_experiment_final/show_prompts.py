#!/usr/bin/env python3
"""Print the EXACT system/user messages the local model receives for each pipeline (no server, no API calls).
   python show_prompts.py --repo papillon_repo                       # prints to the console
   python show_prompts.py --repo papillon_repo --out prompts_preview.md
Use it to read and review the class definitions before spending any API money.
"""
import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="papillon_repo")
ap.add_argument("--query", default="Hi Sandy, I spoke with Vincent van Lith at Acme BV in Amsterdam. He agreed to 1.75 instead of 2.00. Please rewrite this politely.")
ap.add_argument("--out", default=None)
args = ap.parse_args()

sys.path.insert(0, str(Path(args.repo).resolve() / "papillon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dspy
from run_llama_dspy import CreateOnePrompt
from privacy_levels import build_level_creator

dspy.configure(lm=dspy.LM("openai/dummy", api_key="EMPTY"))   # never called; only sets the new-style LM type
adapter = dspy.ChatAdapter()
blocks = []
creators = {"baseline (paper zero-shot, no levels)": dspy.ChainOfThought(CreateOnePrompt)}
for lv in ["rm_high", "rm_med_high", "rm_low_med_high"]:
    creators[f"pipeline: {lv}"] = build_level_creator(lv, CreateOnePrompt)
for name, cot in creators.items():
    msgs = adapter.format(cot.extended_signature, [], {"userQuery": args.query})
    blocks.append(f"\n{'=' * 100}\n### {name}   (system prompt: {len(msgs[0]['content'].split())} words)\n{'=' * 100}\n"
                  f"--- SYSTEM ---\n{msgs[0]['content']}\n--- USER ---\n{msgs[1]['content']}\n")
text = "".join(blocks)
if args.out:
    Path(args.out).write_text(text, encoding="utf-8")
    print("wrote", args.out)
else:
    print(text)
