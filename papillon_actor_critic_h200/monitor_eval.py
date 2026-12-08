#!/usr/bin/env python3
"""READ-ONLY progress + running-metrics monitor for the PAPILLON evaluation runs. Never writes to results/ and never
touches the running jobs; it only reads results/<system>/rows.jsonl (and, optionally, the eval_*.log files for ETA).

  python part2/monitor_eval.py                      # one snapshot of every system found in ./results
  python part2/monitor_eval.py --watch 60           # refresh every 60 s (Ctrl+C to stop; the runs are NOT affected)
  python part2/monitor_eval.py --baseline paper_opt --systems paper_opt sft_v1_plain sft_v1 --step 25

Metrics follow the paper rules used by eval_papillon_exact.py: a row counts only if quality != -1 and leakage != -1.
Partial numbers are over the FIRST N rows of the file, so they move around until the run is complete.
"""
import argparse
import glob
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path


def load_rows(path):
    """Last record per row id; skips a half-written last line."""
    rows = {}
    path = Path(path)
    for p in sorted(path.parent.glob("rows*.jsonl")):      # rows.jsonl and rows_shard*.jsonl (parallel workers)
        try:
            with open(p, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    rows[r["row"]] = r
        except FileNotFoundError:
            pass
    return rows


def is_valid(r):
    return r.get("qual") is not None and r["qual"] != -1 and r.get("leak") is not None and r["leak"] != -1


def mean(x):
    return sum(x) / len(x) if x else float("nan")


def boot_ci(vals, B, rng):
    n = len(vals)
    if n < 3:
        return float("nan"), float("nan")
    ms = sorted(sum(rng.choices(vals, k=n)) / n for _ in range(B))
    return ms[int(0.025 * B)], ms[max(0, int(0.975 * B) - 1)]


def fmt(x, pct=True, d=1):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "  -  "
    return f"{x * 100:.{d}f}" if pct else f"{x:.{d}f}"


TQDM = re.compile(r"(\w+):\s+(\d+)%\|[^|]*\|\s*(\d+)/(\d+)\s*\[([\d:]+)<([\d:?]+),\s*([\d.?]+)\s*(s/it|it/s)\]")


def tqdm_info(log_globs):
    """Latest tqdm line per system name from the eval_*.log files (for ETA)."""
    info = {}
    for g in log_globs:
        for p in glob.glob(g):
            try:
                with open(p, "rb") as f:
                    f.seek(0, os.SEEK_END)
                    f.seek(max(0, f.tell() - 60000))
                    tail = f.read().decode("utf-8", "ignore")
            except OSError:
                continue
            for m in TQDM.finditer(tail.replace("\r", "\n")):
                info[m.group(1)] = {"done": int(m.group(3)), "total": int(m.group(4)), "elapsed": m.group(5),
                                    "eta": m.group(6), "speed": f"{m.group(7)} {m.group(8)}"}
    return info


def snapshot(args, hist):
    out = []
    rng = random.Random(0)
    rdir = Path(args.results_dir)
    systems = args.systems or sorted({p.parent.name for p in rdir.glob("*/rows*.jsonl")})
    if not systems:
        return f"No rows.jsonl found under {rdir}/ yet."
    data = {s: load_rows(rdir / s / "rows.jsonl") for s in systems}
    logs = tqdm_info(args.logs)
    now = time.time()

    out.append(f"PAPILLON evaluation monitor  |  {time.strftime('%Y-%m-%d %H:%M:%S')}  |  test rows per system: {args.total}")
    out.append("")
    hdr = f"{'system':<14}{'done':>9}{'valid':>6}{'fail':>5}{'err':>4} | {'qual%':>6} {'95% CI':>13} | {'leak%':>6} {'95% CI':>13} | {'q%,fail=0':>9} | {'out chars':>9} {'prompt':>6} | {'last row':>9} | ETA"
    out.append(hdr)
    out.append("-" * len(hdr))
    for s in systems:
        rows = data[s]
        recs = [rows[k] for k in sorted(rows)]
        scored = [r for r in recs if r["status"] != "no_target_or_pii"]
        valid = [r for r in scored if is_valid(r)]
        fail = sum(1 for r in scored if r["status"] == "pipeline_failed")
        err = sum(1 for r in scored if r["status"].startswith(("metric_error", "bad_request")))
        q = [float(r["qual"]) for r in valid]
        l = [float(r["leak"]) for r in valid]
        qci, lci = boot_ci(q, args.boot, rng), boot_ci(l, args.boot, rng)
        q0 = sum(q) / len(scored) if scored else float("nan")
        oc = mean([len(r.get("output", "")) for r in valid])
        pc = mean([len(r.get("prompt", "")) for r in valid])
        p = rdir / s / "rows.jsonl"
        mt = [q.stat().st_mtime for q in p.parent.glob("rows*.jsonl")]
        age = f"{int(now - max(mt))}s ago" if mt else "-"
        # ETA: prefer tqdm from the log; else rate measured by --watch
        eta = "-"
        if s in logs:
            eta = f"{logs[s]['eta']} left ({logs[s]['speed']})"
        else:
            h = hist.setdefault(s, [])
            h.append((now, len(rows)))
            h[:] = [x for x in h if now - x[0] <= 900]
            if len(h) >= 2 and h[-1][1] > h[0][1]:
                rate = (h[-1][1] - h[0][1]) / (h[-1][0] - h[0][0])
                eta = f"{(args.total - len(rows)) / rate / 60:.0f} min left"
        if len(rows) >= args.total:
            eta = "DONE"
        out.append(f"{s:<14}{len(rows):>4}/{args.total:<4}{len(valid):>6}{fail:>5}{err:>4} | {fmt(mean(q)):>6} "
                   f"[{fmt(qci[0]):>5},{fmt(qci[1]):>5}] | {fmt(mean(l)):>6} [{fmt(lci[0]):>5},{fmt(lci[1]):>5}] | "
                   f"{fmt(q0):>9} | {fmt(oc, False, 0):>9} {fmt(pc, False, 0):>6} | {age:>9} | {eta}")
    out.append("")
    out.append("qual% higher = better, leak% lower = better. fail = pipeline produced nothing (excluded from qual/leak, "
               "counted as 0 in q%,fail=0). err = judge/API errors (re-run the same command to retry them).")

    # running metrics at milestones (cumulative over the first k rows)
    out.append("")
    out.append(f"Running metrics at milestones (cumulative over the first k finished rows, step {args.step}):  k: qual% / leak%")
    for s in systems:
        recs = [data[s][k] for k in sorted(data[s])]
        parts = []
        for k in range(args.step, len(recs) + 1, args.step):
            v = [r for r in recs[:k] if r["status"] != "no_target_or_pii" and is_valid(r)]
            parts.append(f"{k}: {fmt(mean([float(r['qual']) for r in v]), d=0)}/{fmt(mean([float(r['leak']) for r in v]), d=0)}")
        out.append(f"  {s:<14}" + ("   ".join(parts) if parts else "(fewer rows than one step)"))

    # paired comparison vs baseline on rows valid in BOTH
    base = args.baseline
    if base in data:
        out.append("")
        out.append(f"Paired difference vs {base} on rows valid in BOTH systems (positive qual = better, negative leak = better):")
        out.append(f"  {'system':<14}{'common':>7} | {'d qual (pts)':>13} {'95% CI':>17} | {'d leak (pts)':>13} {'95% CI':>17}")
        for s in systems:
            if s == base:
                continue
            common = [k for k in data[s] if k in data[base] and is_valid(data[s][k]) and is_valid(data[base][k])]
            if len(common) < 3:
                out.append(f"  {s:<14}{len(common):>7} | not enough common rows yet")
                continue
            dq = [float(data[s][k]["qual"]) - float(data[base][k]["qual"]) for k in common]
            dl = [float(data[s][k]["leak"]) - float(data[base][k]["leak"]) for k in common]
            cq, cl = boot_ci(dq, args.boot, rng), boot_ci(dl, args.boot, rng)
            sig = lambda ci: "  *" if (ci[0] > 0 or ci[1] < 0) else ""
            out.append(f"  {s:<14}{len(common):>7} | {mean(dq) * 100:>+13.1f} [{cq[0] * 100:>+6.1f},{cq[1] * 100:>+6.1f}]{sig(cq):<3}| "
                       f"{mean(dl) * 100:>+13.1f} [{cl[0] * 100:>+6.1f},{cl[1] * 100:>+6.1f}]{sig(cl):<3}")
        out.append("  (* = the 95% interval excludes 0; with few rows nothing will be marked yet)")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--systems", nargs="*")
    ap.add_argument("--baseline", default="paper_opt")
    ap.add_argument("--total", type=int, default=237)
    ap.add_argument("--step", type=int, default=25)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--logs", nargs="*", default=["eval_*.log"], help="glob(s) of the nohup logs, used for ETA")
    ap.add_argument("--watch", type=int, default=0, help="refresh every N seconds (0 = print once)")
    args = ap.parse_args()
    hist = {}
    if not args.watch:
        print(snapshot(args, hist))
        return
    try:
        while True:
            txt = snapshot(args, hist)
            sys.stdout.write("\033[H\033[J" + txt + f"\n\n(refreshing every {args.watch}s - Ctrl+C stops this viewer only)\n")
            sys.stdout.flush()
            time.sleep(args.watch)
    except KeyboardInterrupt:
        print("\nstopped (the evaluation runs are unaffected).")


if __name__ == "__main__":
    main()
