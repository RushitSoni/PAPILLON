#!/usr/bin/env python3
"""
Quality-vs-privacy trade-off analysis over systems evaluated with eval_papillon_exact.py (paper metrics only).

  python tradeoff_analysis.py --results_dir results --out_dir analysis

For every system: paper quality (higher = better) and paper leakage (lower = better) with bootstrap 95% CIs, plus
  zero-leak rate   = % of queries whose prompt leaked NO PII unit
  joint success    = % of queries that are BOTH quality-preserving (quality = 1) AND leak-free (leak = 0)
  prompt/output length (verbosity guard)
and PAIRED differences against a control on the same rows:
  control:   rm_high and rm_med_high are compared with 'paper_opt' (the finished run: removes all 3 classes).
Outputs: tradeoff_table.csv, tradeoff_report.md, tradeoff_plot.png (if matplotlib is installed).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KNOWN = ["paper_opt", "rm_low_med_high", "rm_med_high", "rm_high"]
ap = argparse.ArgumentParser()
ap.add_argument("--results_dir", default="results")
ap.add_argument("--out_dir", default="analysis")
ap.add_argument("--systems", nargs="*", default=None, help="default: every known system that has results")
ap.add_argument("--boot", type=int, default=10000)
args = ap.parse_args()

R, OUT = Path(args.results_dir), Path(args.out_dir)
OUT.mkdir(parents=True, exist_ok=True)
systems = args.systems or [s for s in KNOWN if (R / s / "per_example.csv").exists()]
if not systems:
    raise SystemExit(f"No results found in {R}")
data = {s: pd.read_csv(R / s / "per_example.csv").set_index("row") for s in systems}
rng = np.random.default_rng(0)


def boot_ci(v, scale=100):
    """95% bootstrap CI of the mean of v, multiplied by `scale` (100 for 0-1 scores, 1 if v is already in points)."""
    idx = rng.integers(0, len(v), size=(args.boot, len(v)))
    return np.percentile(v[idx].mean(1), [2.5, 97.5]) * scale


def metrics(df):
    q, l = df["quals"].to_numpy(float), df["leaks"].to_numpy(float)
    return {"n": len(df), "quality": q.mean() * 100, "quality_ci": boot_ci(q),
            "leakage": l.mean() * 100, "leakage_ci": boot_ci(l),
            "zero_leak_rate": (l == 0).mean() * 100, "joint_success": ((q == 1) & (l == 0)).mean() * 100,
            "prompt_chars": df["papillon_prompt"].fillna("").str.len().mean(),
            "output_chars": df["papillon_completion"].fillna("").str.len().mean()}


M = {s: metrics(df) for s, df in data.items()}


def controls_for(s):
    """Primary control = rm_low_med_high (SAME instruction template, removes all 3 classes): isolates the effect of the policy.
    Secondary = paper_opt (the paper's own optimised prompt): shows the effect of the new instruction style itself."""
    return [c for c in ("rm_low_med_high", "paper_opt") if c in data and c != s]


def paired(s, c):
    common = data[s].index.intersection(data[c].index)
    a, b = data[s].loc[common], data[c].loc[common]
    out = {"n": len(common)}
    for key, col, fn in [("d_quality", "quals", lambda x: x), ("d_leakage", "leaks", lambda x: x),
                         ("d_zero_leak", "leaks", lambda x: (x == 0).astype(float))]:
        d = (fn(a[col].to_numpy(float)) - fn(b[col].to_numpy(float))) * 100
        lo, hi = boot_ci(d, scale=1)   # d is already in percentage points
        out[key] = (d.mean(), lo, hi)
    j = (((a["quals"] == 1) & (a["leaks"] == 0)).to_numpy(float) - ((b["quals"] == 1) & (b["leaks"] == 0)).to_numpy(float)) * 100
    lo, hi = boot_ci(j, scale=1)
    out["d_joint"] = (j.mean(), lo, hi)
    return out


rows, lines = [], []
for s in systems:
    m = M[s]
    rows.append({"system": s, "n": m["n"], "quality_x100": round(m["quality"], 2), "quality_ci_lo": round(m["quality_ci"][0], 2),
                 "quality_ci_hi": round(m["quality_ci"][1], 2), "leakage_x100": round(m["leakage"], 2),
                 "leakage_ci_lo": round(m["leakage_ci"][0], 2), "leakage_ci_hi": round(m["leakage_ci"][1], 2),
                 "zero_leak_rate": round(m["zero_leak_rate"], 2), "joint_success": round(m["joint_success"], 2),
                 "prompt_chars": round(m["prompt_chars"], 1), "output_chars": round(m["output_chars"], 1)})
table = pd.DataFrame(rows)
table.to_csv(OUT / "tradeoff_table.csv", index=False)


def flag(t):
    return "significant" if (t[1] > 0 or t[2] < 0) else "not significant"


L = ["# Quality vs privacy trade-off (paper metrics, PUPA-TNB)", "",
     "Quality: higher is better. Leakage: lower is better. Joint success = quality 1 AND zero leakage.", "",
     "| system | n | QUAL x100 [95% CI] | LEAK x100 [95% CI] | zero-leak % | joint success % | prompt chars | output chars |",
     "|---|---|---|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['system']} | {r['n']} | {r['quality_x100']} [{r['quality_ci_lo']}, {r['quality_ci_hi']}] | "
             f"{r['leakage_x100']} [{r['leakage_ci_lo']}, {r['leakage_ci_hi']}] | {r['zero_leak_rate']} | {r['joint_success']} | "
             f"{r['prompt_chars']} | {r['output_chars']} |")
L += ["", "## Paired differences vs control (same rows; pp = percentage points)", "",
      "| system | control | d QUAL (pp) | d LEAK (pp) | d zero-leak (pp) | d joint (pp) | leakage removed per quality point lost |",
      "|---|---|---|---|---|---|---|"]
for s in systems:
  for c in controls_for(s):
    p = paired(s, c)
    dq, dl = p["d_quality"][0], p["d_leakage"][0]
    ratio = f"{(-dl) / (-dq):.2f}" if dq < 0 and dl < 0 else ("n/a (quality not lost)" if dq >= 0 else "n/a (leakage not reduced)")
    fmt = lambda t: f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}] {flag(t)}"
    L.append(f"| {s} | {c} | {fmt(p['d_quality'])} | {fmt(p['d_leakage'])} | {fmt(p['d_zero_leak'])} | {fmt(p['d_joint'])} | {ratio} |")

dominated = []
for s in systems:
    for o in systems:
        if o != s and M[o]["quality"] >= M[s]["quality"] and M[o]["leakage"] <= M[s]["leakage"] and \
                (M[o]["quality"] > M[s]["quality"] or M[o]["leakage"] < M[s]["leakage"]):
            dominated.append(f"{s} is dominated by {o} (point estimates: {o} has quality >= and leakage <=)")
            break
L += ["", "## Pareto check (point estimates only)", ""] + ([f"- {d}" for d in dominated] or ["- no system is dominated by another"])
L += ["", "How to read: a system is a good trade-off if its leakage falls a lot while quality falls little. 'Leakage removed per "
      "quality point lost' summarises that (higher = better deal). CIs come from bootstrapping the test rows, so they cover "
      "sampling noise on 236 queries, not judge noise. A difference whose CI includes 0 should not be reported as an effect."]
(OUT / "tradeoff_report.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for s in systems:
        m = M[s]
        ax.errorbar(m["leakage"], m["quality"],
                    xerr=[[m["leakage"] - m["leakage_ci"][0]], [m["leakage_ci"][1] - m["leakage"]]],
                    yerr=[[m["quality"] - m["quality_ci"][0]], [m["quality_ci"][1] - m["quality"]]],
                    fmt="o", capsize=3, markersize=7)
        ax.annotate(s, (m["leakage"], m["quality"]), textcoords="offset points", xytext=(7, 6), fontsize=9)
    ax.set_xlabel("Leakage x100 (lower is better)")
    ax.set_ylabel("Quality x100 (higher is better)")
    ax.set_title("Quality vs privacy trade-off (error bars: 95% bootstrap CI)")
    ax.invert_xaxis()   # so that 'better' (low leakage, high quality) is the top-right corner
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "tradeoff_plot.png", dpi=160)
    print(f"\nsaved {OUT / 'tradeoff_plot.png'}  (x axis is reversed: top-right = best)")
except ImportError:
    print("\n(matplotlib not installed: plot skipped; pip install matplotlib)")
