#!/usr/bin/env python3
"""Rough call-count / wall-time / cost estimator for papillon_asq_phi.ipynb.
All latency/throughput/price inputs are ASSUMPTIONS - override them with numbers measured from your smoke run
(the per-row `latency_s` in runs/<tag>/*.jsonl is a good source).

  python scripts/estimate.py                         # presets: smoke, pilot, full
  python scripts/estimate.py --n-phi 300 --n-neg 80 --workers 16 --local-tps 1200
"""
import argparse

def estimate(n_phi, n_neg, workers, ans_s, judge_s, local_tps, startup_min, a):
    n = n_phi + n_neg
    # remote calls per stage: (answer calls, quality-judge calls, leak-judge calls); local: output tokens
    st = {
      "gold generation":       dict(ans=n,     q=0,                lk=0,     loc=0),
      "oracle_redaction":      dict(ans=n_phi, q=2*n_phi,          lk=n_phi, loc=0),
      "papillon (PHI)":        dict(ans=n_phi, q=2*n_phi,          lk=n_phi, loc=n_phi*a.tok_papillon),
      "papillon (negatives)":  dict(ans=n_neg, q=2*n_neg,          lk=0,     loc=n_neg*a.tok_papillon),
      "local_only (PHI)":      dict(ans=0,     q=2*n_phi,          lk=0,     loc=n_phi*a.tok_local),
      "local_only (negatives)":dict(ans=0,     q=2*n_neg,          lk=0,     loc=n_neg*a.tok_local),
    }
    rows, tot_calls, tot_loc_calls, wall, tin, tout = [], 0, 0, startup_min * 60, 0, 0
    for name, d in st.items():
        calls = d["ans"] + d["q"] + d["lk"]
        api_s = d["ans"] * ans_s + (d["q"] + d["lk"]) * judge_s
        loc_s = d["loc"] / local_tps if d["loc"] else 0
        stage = max(api_s / workers, loc_s)           # API and local work overlap across examples
        wall += stage; tot_calls += calls
        tin  += d["ans"] * a.ans_in + d["q"] * a.q_in + d["lk"] * a.lk_in
        tout += d["ans"] * a.ans_out + d["q"] * a.q_out + d["lk"] * a.lk_out
        rows.append((name, calls, d["loc"], stage / 60, "local" if loc_s > api_s / workers else "API"))
    cost = tin / 1e6 * a.price_in + tout / 1e6 * a.price_out
    return rows, tot_calls, wall / 60, cost

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-phi", type=int); ap.add_argument("--n-neg", type=int)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--ans-latency", type=float, default=6.0, help="s per remote answer call (~800 output tokens)")
    ap.add_argument("--judge-latency", type=float, default=3.0, help="s per remote judge call")
    ap.add_argument("--local-tps", type=float, default=500, help="aggregate local tokens/s (rtx6000-mig + 8 parallel ~500; full GPU ~1200)")
    ap.add_argument("--startup-min", type=float, default=5.0, help="job start + model load + warm-up")
    ap.add_argument("--tok-papillon", type=int, default=650); ap.add_argument("--tok-local", type=int, default=500)
    ap.add_argument("--ans-in", type=int, default=60);  ap.add_argument("--ans-out", type=int, default=800)
    ap.add_argument("--q-in", type=int, default=2000);  ap.add_argument("--q-out", type=int, default=200)
    ap.add_argument("--lk-in", type=int, default=300);  ap.add_argument("--lk-out", type=int, default=150)
    ap.add_argument("--price-in", type=float, default=0.05, help="USD / 1M input tokens (assumed OpenAI list price)")
    ap.add_argument("--price-out", type=float, default=0.40, help="USD / 1M output tokens")
    a = ap.parse_args()
    presets = [("custom", a.n_phi, a.n_neg)] if a.n_phi else [("smoke", 20, 10), ("pilot", 200, 50), ("full", 832, 219)]
    for tag, n_phi, n_neg in presets:
        rows, calls, minutes, cost = estimate(n_phi, n_neg or 0, a.workers, a.ans_latency, a.judge_latency, a.local_tps, a.startup_min, a)
        print(f"\n== {tag}: {n_phi} PHI + {n_neg} negatives | workers={a.workers} | local {a.local_tps:.0f} tok/s ==")
        print(f"{'stage':26}{'remote calls':>13}{'local out tok':>15}{'~min':>8}  bound by")
        for name, c, loc, m, b in rows:
            print(f"{name:26}{c:>13,}{loc:>15,}{m:>8.1f}  {b}")
        print(f"TOTAL remote calls {calls:,} | wall ~{minutes:.0f} min (~{minutes/60:.1f} h) | API cost ~${cost:.2f} (at assumed prices)")
