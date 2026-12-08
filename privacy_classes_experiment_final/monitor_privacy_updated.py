#!/usr/bin/env python3
"""READ-ONLY progress + running-metrics monitor for the privacy-class experiment (rm_high / rm_med_high / rm_low_med_high vs paper_opt).
Never writes to results/ and never touches the running jobs; it only reads results/<system>/rows.jsonl, the eval_*.log
files (ETA), run_all.log (auto-stop countdown) and the data file (for --show).

Put it in the experiment folder (next to run_all.sh) and run it from there:
  python3 monitor_privacy.py                        # one snapshot: progress, running metrics, paired diff vs paper_opt
  python3 monitor_privacy.py --watch 60             # refresh every 60 s (Ctrl+C stops the viewer only)
  python3 monitor_privacy.py --show 3               # also print the last 3 created prompts per system next to the user query
  python3 monitor_privacy.py --systems paper_opt rm_low_med_high rm_high rm_med_high --step 25

Metrics follow the paper rules used by eval_papillon_exact.py: a row counts only if quality != -1 and leakage != -1.
Partial numbers are over the FIRST N rows of the file, so they move around until the run is complete.
The class-based policy comparison is: rm_high vs rm_med_high vs rm_low_med_high. paper_opt is retained as the instruction-style/baseline comparison.
"""
import argparse
import csv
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
    try:
        with open(path, encoding="utf-8") as f:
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


def run_status(log_path="run_all.log"):
    """Auto-stop countdown + server job, read from run_all.log (no Slurm calls)."""
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 200000))
            lines = f.read().decode("utf-8", "ignore").splitlines()
    except OSError:
        return ["Run status: run_all.log not found here (run this from the experiment folder)."]
    stop = job = last = None
    for ln in lines:
        m = re.search(r"stops automatically at ([\d-]+ [\d:]+)", ln)
        if m:
            stop = m.group(1)
        m = re.search(r"(?:submitted|re-using running) server job (\d+)", ln)
        if m:
            job = m.group(1)
    last = lines[-1] if lines else ""
    out = []
    if stop:
        try:
            left = time.mktime(time.strptime(stop, "%Y-%m-%d %H:%M:%S")) - time.time()
            out.append(f"Auto-stop at {stop}  ({'%.1f h left' % (left / 3600) if left > 0 else 'time budget already passed'})"
                       + (f"  |  GPU server job {job}" if job else ""))
        except ValueError:
            pass
    ended = [ln for ln in lines[-8:] if any(k in ln for k in ("ALL DONE", "TIME BUDGET", "FAILED", "cancelling server"))]
    out.append("Last log line: " + (last[:150] if last else "-"))
    if ended:
        out.append("  -> the run has ended; see run_all.log. Rerun `bash launch.sh` to resume if it was cut off.")
    return out


def show_prompts(args, systems, data):
    """Last N finished rows per system: user query, created prompt, and which PII units still appear in it (substring check)."""
    out = ["", f"Last {args.show} created prompts per system (PII check = simple case-insensitive substring match, an approximation of the judge):"]
    try:
        with open(args.data_file, encoding="utf-8", newline="") as f:
            table = list(csv.DictReader(f))
    except OSError:
        return out + [f"  (cannot read {args.data_file}; use --data_file)"]
    for s in systems:
        if s == args.baseline and len(systems) > 1 and args.show_baseline is False:
            continue
        recs = list(data[s].values())[-args.show:]
        out.append("")
        out.append(f"=== {s}")
        for r in recs:
            i = r["row"]
            row = table[i] if i < len(table) else {}
            prompt = r.get("prompt", "") or ""
            units = [u for u in (row.get("pii_units") or "").split("||") if u.strip()]
            hit = [u for u in dict.fromkeys(units) if u.lower() in prompt.lower()]
            out.append(f"- row {i}  qual={r.get('qual')}  leak={r.get('leak')}  status={r['status']}")
            out.append(f"  query : {(row.get('user_query') or '')[:260].strip()!r}")
            out.append(f"  prompt: {prompt[:420].strip()!r}")
            out.append(f"  PII units: {len(set(units))}; still visible in prompt (substring): {hit if hit else 'none'}")
    return out


def snapshot(args, hist):
    out = []
    rng = random.Random(0)
    rdir = Path(args.results_dir)
    systems = args.systems or [x for x in ("paper_opt", "rm_low_med_high", "rm_high", "rm_med_high") if (rdir / x / "rows.jsonl").exists()] \
        or sorted(p.parent.name for p in rdir.glob("*/rows.jsonl"))
    if not systems:
        return f"No rows.jsonl found under {rdir}/ yet."
    data = {s: load_rows(rdir / s / "rows.jsonl") for s in systems}
    logs = tqdm_info(args.logs)
    W = max(14, max(len(x) for x in systems)) + 1   # system-name column width (rm_low_med_high is 15 chars)
    now = time.time()

    out.append(f"PAPILLON privacy-class monitor  |  {time.strftime('%Y-%m-%d %H:%M:%S')}  |  test rows per system: {args.total}")
    out.extend(run_status(args.run_log))
    out.append("")
    hdr = f"{'system':<{W}}{'done':>9}{'valid':>6}{'fail':>5}{'err':>4} | {'qual%':>6} {'95% CI':>13} | {'leak%':>6} {'95% CI':>13} | {'q%,fail=0':>9} | {'out chars':>9} {'prompt':>6} | {'last row':>9} | ETA"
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
        age = f"{int(now - p.stat().st_mtime)}s ago" if p.exists() else "-"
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
        out.append(f"{s:<{W}}{len(rows):>4}/{args.total:<4}{len(valid):>6}{fail:>5}{err:>4} | {fmt(mean(q)):>6} "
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
        out.append(f"  {s:<{W}}" + ("   ".join(parts) if parts else "(fewer rows than one step)"))

    # paired comparison among the class-based policy variants.
    # These systems use the same class-based prompt template, so this isolates
    # the effect of which PII classes are removed.
    policy_systems = [s for s in ("rm_high", "rm_med_high", "rm_low_med_high") if s in data]
    if len(policy_systems) >= 2:
        out.append("")
        out.append("Class-based policy comparison (same template; positive qual = better, negative leak = better):")
        pairs = [(policy_systems[i], policy_systems[j]) for i in range(len(policy_systems)) for j in range(i + 1, len(policy_systems))]
        LW = max(len(f"{a} vs {b}") for a, b in pairs)
        out.append(f"  {'comparison':<{LW}} | {'common':>6} | {'d qual (pts)':>13} {'95% CI':>17} | {'d leak (pts)':>13} {'95% CI':>17}")
        for a, b in pairs:
            label = f"{a} vs {b}"
            common = [k for k in data[a]
                      if k in data[b] and is_valid(data[a][k]) and is_valid(data[b][k])]
            if len(common) < 3:
                out.append(f"  {label:<{LW}} | {len(common):>6} | not enough common rows yet")
                continue
            dq = [float(data[a][k]["qual"]) - float(data[b][k]["qual"]) for k in common]
            dl = [float(data[a][k]["leak"]) - float(data[b][k]["leak"]) for k in common]
            cq, cl = boot_ci(dq, args.boot, rng), boot_ci(dl, args.boot, rng)
            sig = lambda ci: "  *" if (ci[0] > 0 or ci[1] < 0) else ""
            out.append(
                f"  {label:<{LW}} | {len(common):>6} | "
                f"{mean(dq) * 100:>+13.1f} [{cq[0] * 100:>+6.1f},{cq[1] * 100:>+6.1f}]{sig(cq):<3}| "
                f"{mean(dl) * 100:>+13.1f} [{cl[0] * 100:>+6.1f},{cl[1] * 100:>+6.1f}]{sig(cl):<3}"
            )

        # Ranking on the rows valid in ALL policy systems (like-for-like; own-rows means would compare different row subsets).
        common_all = [k for k in data[policy_systems[0]]
                      if all(k in data[x] and is_valid(data[x][k]) for x in policy_systems)]
        out.append("")
        if len(common_all) < 3:
            out.append("Current class-based ranking: not enough rows valid in all class-based systems yet.")
        else:
            qm = {x: mean([float(data[x][k]["qual"]) for k in common_all]) for x in policy_systems}
            lm = {x: mean([float(data[x][k]["leak"]) for k in common_all]) for x in policy_systems}
            qrank = sorted(qm.items(), key=lambda t: t[1], reverse=True)
            lrank = sorted(lm.items(), key=lambda t: t[1])
            out.append(f"Current class-based ranking on the {len(common_all)} rows valid in all of them (point estimates; see CIs above):")
            out.append("  quality : " + " > ".join(f"{x} ({v*100:.1f}%)" for x, v in qrank))
            out.append("  leakage : " + " < ".join(f"{x} ({v*100:.1f}%)" for x, v in lrank))

    # paired comparison vs baseline on rows valid in BOTH
    base = args.baseline
    if base in data:
        out.append("")
        out.append(f"Paired difference vs {base} on rows valid in BOTH systems (positive qual = better, negative leak = better):")
        out.append(f"  {'system':<{W}}{'common':>7} | {'d qual (pts)':>13} {'95% CI':>17} | {'d leak (pts)':>13} {'95% CI':>17}")
        for s in systems:
            if s == base:
                continue
            common = [k for k in data[s] if k in data[base] and is_valid(data[s][k]) and is_valid(data[base][k])]
            if len(common) < 3:
                out.append(f"  {s:<{W}}{len(common):>7} | not enough common rows yet")
                continue
            dq = [float(data[s][k]["qual"]) - float(data[base][k]["qual"]) for k in common]
            dl = [float(data[s][k]["leak"]) - float(data[base][k]["leak"]) for k in common]
            cq, cl = boot_ci(dq, args.boot, rng), boot_ci(dl, args.boot, rng)
            sig = lambda ci: "  *" if (ci[0] > 0 or ci[1] < 0) else ""
            out.append(f"  {s:<{W}}{len(common):>7} | {mean(dq) * 100:>+13.1f} [{cq[0] * 100:>+6.1f},{cq[1] * 100:>+6.1f}]{sig(cq):<3}| "
                       f"{mean(dl) * 100:>+13.1f} [{cl[0] * 100:>+6.1f},{cl[1] * 100:>+6.1f}]{sig(cl):<3}")
        out.append("  (* = the 95% interval excludes 0; with few rows nothing will be marked yet)")
    if args.show > 0:
        out.extend(show_prompts(args, systems, data))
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
    ap.add_argument("--show", type=int, default=0, help="also print the last N created prompts per system (0 = off)")
    ap.add_argument("--show_baseline", action="store_true", help="with --show: include the baseline system too")
    ap.add_argument("--data_file", default="papillon_repo/pupa/PUPA_TNB.csv", help="for --show")
    ap.add_argument("--run_log", default="run_all.log", help="log written by launch.sh / run_all.sh (auto-stop countdown)")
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
