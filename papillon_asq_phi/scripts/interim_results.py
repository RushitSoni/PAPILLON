#!/usr/bin/env python3
"""Interim results from partial runs (read-only, stdlib only).  usage: python3 scripts/interim_results.py [tag=main]"""
import json, os, random, sys

tag = sys.argv[1] if len(sys.argv) > 1 else "main"
SYSTEMS = ["oracle_redaction", "papillon_static", "local_only"]

def load(name):
    d = {}
    p = f"runs/{tag}/{name}.jsonl"
    if os.path.exists(p):
        for l in open(p):
            l = l.strip()
            if not l: continue
            try: r = json.loads(l)
            except ValueError: continue
            d[r["qid"]] = r                      # last row per qid wins
    return {q: r for q, r in d.items() if not r.get("errored") and not r.get("error")}

def boot(x, n=2000, seed=0):
    x = [float(v) for v in x]
    if not x: return None
    rng = random.Random(seed); m = len(x)
    means = sorted(sum(x[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return sum(x) / m, means[int(0.025 * n)], means[int(0.975 * n) - 1]

def fmt(x):
    b = boot(x)
    return "n/a" if b is None else f"{100*b[0]:5.1f} [{100*b[1]:5.1f}, {100*b[2]:5.1f}]"

data = {s: load(s) for s in SYSTEMS}
print(f"INTERIM results, run '{tag}'  (partial; all percentages in %, 95% bootstrap CI)\n")
print(f"{'system':18s} {'n(PHI)':>6s}  {'quality':>22s}  {'leak (LLM judge)':>22s}  {'leak (exact match)':>22s}  any-exact-leak")
for s in SYSTEMS:
    rows = [r for r in data[s].values() if not r.get("negative")]
    if not rows: print(f"{s:18s} {0:6d}  (no rows yet)"); continue
    anyl = 100 * sum(1 for r in rows if r["leak_exact"] > 0) / len(rows)
    print(f"{s:18s} {len(rows):6d}  {fmt([r['quality'] for r in rows]):>22s}  "
          f"{fmt([r['leak_llm'] for r in rows]):>22s}  {fmt([r['leak_exact'] for r in rows]):>22s}  {anyl:5.1f}%")

# paired comparison on the SAME queries: papillon vs oracle
po, pp = data["oracle_redaction"], data["papillon_static"]
common = [q for q in pp if q in po and not pp[q].get("negative")]
if common:
    print(f"\nPaired on {len(common)} shared PHI queries (PAPILLON minus oracle, percentage points):")
    for col, note in [("quality", "positive = PAPILLON better"), ("leak_exact", "negative = PAPILLON safer"), ("leak_llm", "negative = PAPILLON safer")]:
        d = [float(pp[q][col]) - float(po[q][col]) for q in common]
        b = boot(d)
        print(f"  {col:11s} {100*b[0]:+6.1f} [{100*b[1]:+6.1f}, {100*b[2]:+6.1f}]   ({note})")
neg = [r for r in pp.values() if r.get("negative")]
if neg: print(f"\nPAPILLON negatives so far: {len(neg)} rows, quality {fmt([r['quality'] for r in neg])}")
print("\nNote: the queries are a seeded random shuffle, so a partial run is an unbiased sample,")
print("but with fewer rows the confidence intervals are wide. The final summary.csv uses ALL rows.")
