#!/usr/bin/env python3
"""Progress of a run.  usage: python3 scripts/progress.py [tag=main] [--watch]"""
import glob, json, os, re, sys, time, datetime

tag = next((a for a in sys.argv[1:] if not a.startswith("-")), "main")
watch = "--watch" in sys.argv

def total_queries():
    n_phi = n_all = 0
    try:
        n_all = open("data/synthetic_clinical_queries.txt").read().count("===QUERY===")
    except OSError:
        pass
    return n_all

N_ALL = total_queries() or 1051
# gold covers ALL queries (PHI + negatives); oracle_redaction runs on PHI queries only; the other two on all queries
TARGETS = {"data/gold_responses.jsonl": N_ALL, f"runs/{tag}/oracle_redaction.jsonl": 832,
           f"runs/{tag}/papillon_static.jsonl": N_ALL, f"runs/{tag}/local_only.jsonl": N_ALL}
if tag == "smoke":
    TARGETS = {"data/gold_responses.jsonl": 30, f"runs/{tag}/oracle_redaction.jsonl": 20,
               f"runs/{tag}/papillon_static.jsonl": 30, f"runs/{tag}/local_only.jsonl": 30}

def start_time():
    try:
        for l in open("logs/run_all.out"):
            m = re.match(r"\[(\d\d:\d\d:\d\d)\] stage=" + tag, l)
            if m:
                t = datetime.datetime.strptime(m.group(1), "%H:%M:%S").time()
                d = datetime.datetime.combine(datetime.date.today(), t)
                if d > datetime.datetime.now(): d -= datetime.timedelta(days=1)
                return d
    except OSError:
        pass
    return None

def read(path):
    last = {}
    if os.path.exists(path):
        for l in open(path):
            l = l.strip()
            if l:
                try: r = json.loads(l)
                except ValueError: continue
                last[r.get("qid")] = r
    ok = sum(1 for r in last.values() if not r.get("error"))
    err = sum(1 for r in last.values() if r.get("error"))
    return ok, err

def stats(path):
    """(ok_rows, seconds_per_row measured from timestamps, or None)"""
    ts = {}
    if os.path.exists(path):
        for l in open(path):
            l = l.strip()
            if not l: continue
            try: r = json.loads(l)
            except ValueError: continue
            if not r.get("error") and r.get("ts_utc"): ts[r.get("qid")] = r["ts_utc"]
    ok = len(ts)
    if ok < 20: return ok, None
    t = sorted(datetime.datetime.fromisoformat(x) for x in ts.values())
    span = (t[-1] - t[0]).total_seconds()
    return ok, (span / (ok - 1) if span > 0 else None)

# systems run SEQUENTIALLY: oracle -> papillon -> local_only (each: PHI queries, then negatives for the last two)
FACTOR = {"papillon_static": 1.8, "local_only": 0.9}   # GUESS used only for systems that have not started yet

def eta_seconds():
    order = [("oracle_redaction", TARGETS[f"runs/{tag}/oracle_redaction.jsonl"]),
             ("papillon_static", TARGETS[f"runs/{tag}/papillon_static.jsonl"]),
             ("local_only", TARGETS[f"runs/{tag}/local_only.jsonl"])]
    spr = {}; rem = {}
    for name, tot in order:
        ok, r = stats(f"runs/{tag}/{name}.jsonl"); spr[name] = r; rem[name] = max(tot - ok, 0)
    base = spr["oracle_redaction"]
    total = 0.0
    for name, _ in order:
        r = spr[name]
        if r is None:
            if base is None: return None
            r = base * FACTOR.get(name, 1.0)
        total += rem[name] * r
    return total

def show():
    st = start_time(); now = datetime.datetime.now()
    print(f"run '{tag}'   now {now:%H:%M:%S}" + (f"   started {st:%H:%M:%S}   elapsed {str(now-st).split('.')[0]}" if st else ""))
    fr = []
    for path, tot in TARGETS.items():
        ok, err = read(path); f = min(ok / tot, 1.0); fr.append(f)
        bar = "#" * int(f * 30) + "-" * (30 - int(f * 30))
        print(f"{os.path.basename(path):26s} [{bar}] {ok:5d}/{tot:<5d} {f*100:5.1f}%  errors:{err}")
    if min(fr) >= 1:
        print("all parts complete"); return
    e = eta_seconds()
    if e is None:
        print("finish time: not enough data yet (needs ~20 finished rows of oracle_redaction)")
    else:
        fin = now + datetime.timedelta(seconds=e)
        print(f"remaining ~{e/3600:.1f} h -> rough finish ~{fin:%H:%M}   "
              "(measured speed for started systems; papillon/local estimated from oracle speed x1.8/x0.9, a guess)")

if watch:
    try:
        while True:
            os.system("clear"); show(); time.sleep(30)
    except KeyboardInterrupt:
        pass
else:
    show()
