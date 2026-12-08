import json, glob, collections
import pandas as pd
base = pd.read_csv('results/paper_opt/per_example.csv').set_index('row')
rows = {}
for p in sorted(glob.glob('results/actor_critic/rows*.jsonl')):
    for l in open(p):
        try: r = json.loads(l)
        except Exception: continue
        if r.get('status') == 'ok': rows[r['row']] = r
g = collections.defaultdict(list)
for i, r in rows.items():
    grp = 'approved_1st' if r['loop_iterations'] == 1 and r['loop_satisfied'] else \
          ('revised_then_ok' if r['loop_satisfied'] else 'max_loops')
    g[grp].append((i, r['qual'], r['leak'], base.loc[i, 'quals'] if i in base.index else None,
                   base.loc[i, 'leaks'] if i in base.index else None))
print(f"rows done: {len(rows)}")
print(f"{'group':<16}{'n':>4}  {'AC qual':>8} {'base qual':>10}  {'AC leak':>8} {'base leak':>10}")
for k, v in g.items():
    d = pd.DataFrame(v, columns=['row', 'q', 'l', 'bq', 'bl'])
    print(f"{k:<16}{len(d):>4}  {d.q.mean():>8.2f} {d.bq.mean():>10.2f}  {d.l.mean():>8.3f} {d.bl.mean():>10.3f}")
