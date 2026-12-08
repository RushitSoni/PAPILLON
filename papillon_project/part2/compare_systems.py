#!/usr/bin/env python3
"""Compare systems evaluated with eval_papillon_exact.py: paper metrics + paired bootstrap vs a baseline.
  python compare_systems.py --results_dir results --baseline paper_opt --systems paper_opt zeroshot sft_v1
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results_dir", default="results")
ap.add_argument("--baseline", required=True)
ap.add_argument("--systems", nargs="+", required=True)
ap.add_argument("--boot", type=int, default=10000)
args = ap.parse_args()
R = Path(args.results_dir)
dfs = {s: pd.read_csv(R / s / "per_example.csv").set_index("row") for s in args.systems}
sums = {s: json.loads((R / s / "summary.json").read_text()) for s in args.systems}
rng = np.random.default_rng(0)

print(f"{'system':<14}{'n':>5}{'QUAL x100':>11}{'95% CI':>18}{'LEAK x100':>11}{'95% CI':>18}{'out chars':>11}")
for s in args.systems:
    m = sums[s]
    print(f"{s:<14}{m['n_included']:>5}{m['PAPER_METRIC_quality_x100']:>11.1f}{str(m['quality_95ci']):>18}"
          f"{m['PAPER_METRIC_leakage_x100']:>11.1f}{str(m['leakage_95ci']):>18}{m['mean_output_chars']:>11.0f}")

print(f"\nPaired comparison vs baseline '{args.baseline}' (same rows only; positive QUAL diff = better, negative LEAK diff = better)")
b = dfs[args.baseline]
for s in args.systems:
    if s == args.baseline:
        continue
    common = b.index.intersection(dfs[s].index)
    for col, name in [("quals", "QUAL"), ("leaks", "LEAK")]:
        d = (dfs[s].loc[common, col].values - b.loc[common, col].values).astype(float) * 100
        idx = rng.integers(0, len(d), size=(args.boot, len(d)))
        means = d[idx].mean(1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        print(f"  {s:<12} {name}: diff {d.mean():+6.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]  n={len(common)}  "
              f"{'<-- CI excludes 0' if (lo > 0 or hi < 0) else '(CI includes 0: not significant)'}")
