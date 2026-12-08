#!/usr/bin/env python3
"""Remove SFT rows whose query also appears in the eval file (PUPA_TNB). Keeps *.bak copies.
Usage: python check_overlap.py --sft_dir runs\\v2\\sft_dspy --eval_csv PAPILLON\\pupa\\PUPA_TNB.csv"""
import argparse, json, shutil
from pathlib import Path
import pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--sft_dir", required=True); ap.add_argument("--eval_csv", required=True)
a = ap.parse_args()
qs = [q for q in pd.read_csv(a.eval_csv).user_query.dropna() if len(q) > 20]
for name in ("train", "val"):
    f = Path(a.sft_dir) / f"{name}.jsonl"
    rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    keep = [r for r in rows if not any(q in r["messages"][1]["content"] for q in qs)]
    print(f"{name}: {len(rows)} rows, removed {len(rows) - len(keep)} overlapping with eval set")
    if len(keep) != len(rows):
        shutil.copy(f, str(f) + ".bak")
        with open(f, "w", encoding="utf-8") as o:
            for r in keep: o.write(json.dumps(r, ensure_ascii=False) + "\n")
