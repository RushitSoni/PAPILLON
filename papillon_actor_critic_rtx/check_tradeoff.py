import numpy as np, pandas as pd
ac = pd.read_csv('results/actor_critic/per_example.csv').set_index('row')
bs = pd.read_csv('results/paper_opt/per_example.csv').set_index('row')
d = ac.join(bs[['quals','leaks']], rsuffix='_base', how='inner')
d['group'] = np.where((d.loop_iterations==1)&d.loop_satisfied, 'approved_1st',
             np.where(d.loop_satisfied, 'revised_then_ok', 'max_loops'))
rng = np.random.default_rng(0)
def rel(a, b): return 100*(a-b)/b if b else float('nan')
def ci(x, y):
    n = len(x); bsr = []
    for _ in range(2000):
        i = rng.integers(0, n, n)
        bsr.append(x[i].mean() - y[i].mean())
    return np.percentile(bsr, [2.5, 97.5])
print(f"{'group':<16}{'n':>4} | {'AC q':>6}{'base q':>8}{'rel%':>7} | {'AC leak':>8}{'base':>7}{'rel%':>8} | leak diff 95% CI")
for g, x in list(d.groupby('group')) + [('ALL', d)]:
    q, bq, l, bl = x.quals.values, x.quals_base.values, x.leaks.values, x.leaks_base.values
    lo, hi = ci(l, bl)
    print(f"{g:<16}{len(x):>4} | {q.mean():>6.3f}{bq.mean():>8.3f}{rel(q.mean(),bq.mean()):>7.1f} | "
          f"{l.mean():>8.3f}{bl.mean():>7.3f}{rel(l.mean(),bl.mean()):>8.1f} | [{lo:+.3f}, {hi:+.3f}]")
print("\nloops per query:"); print(d.loop_iterations.value_counts().sort_index().to_string())
print("\nstop reasons:"); print(d.loop_stop_reason.value_counts().to_string())
d.to_csv('results/actor_critic/tradeoff_per_query.csv')
print("\nsaved: results/actor_critic/tradeoff_per_query.csv (one line per query: AC vs baseline, group, loops)")
