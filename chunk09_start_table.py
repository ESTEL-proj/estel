"""The table and the criteria (a), (b), (c) from the runs of rule.py: every arm against the lift."""

import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rows = {}
for name in ("chunk09_start_runs",):
    path = os.path.join(HERE, name + ".jsonl")
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            rows[r["target"], r["arm"], r["seed"]] = r
targets, arms = [], []
for t, a, _ in rows:
    targets += [t] * (t not in targets)
    arms += [a] * (a not in arms)


def pairs(target, arm, base):
    seeds = sorted(s for t, a, s in rows if (t, a) == (target, arm) and (t, base, s) in rows)
    return [(rows[target, arm, s], rows[target, base, s]) for s in seeds]


def ratio(ps, it):
    x = np.log([r[f"loss{it}"] / q[f"loss{it}"] for r, q in ps])
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(x.size) if x.size > 1 else np.nan
    return m, se


base = sys.argv[1] if len(sys.argv) > 1 else "lift"
print(f"loss over that of `{base}`: geometric mean [factor of one standard error]; variance over "
      "the target's in the disc: mean (min to max)\n")
print("| target | arm | n | iteration | loss ratio | variance, arm | variance, base | (a) |")
print("| --- | --- | --- | --- | --- | --- | --- | --- |")
for t in targets:
    for a in arms:
        ps = pairs(t, a, base)
        if a == base or not ps:
            continue
        for it in (10, 30, 100, 300, 1000):
            if f"loss{it}" not in ps[0][0]:
                continue
            m, se = ratio(ps, it)
            v = np.array([r[f"var{it}"] for r, _ in ps])
            w = np.array([q[f"var{it}"] for _, q in ps])
            loss_ok = np.exp(m) <= 1.15 or abs(m) <= 2 * se
            var_ok = abs(v.mean() - w.mean()) <= 0.03 or abs(v.mean() - 1) < abs(w.mean() - 1)
            print(f"| {t} | {a} | {len(ps)} | {it} | {np.exp(m):.3g} [{np.exp(se):.2f}] | "
                  f"{v.mean():.3f} ({v.min():.2f} to {v.max():.2f}) | "
                  f"{w.mean():.3f} ({w.min():.2f} to {w.max():.2f}) | "
                  f"{'ok' if loss_ok and var_ok else 'FAILS' + ' loss' * (not loss_ok) + ' variance' * (not var_ok)} |")
counts = collections.Counter((t, a) for t, a, _ in rows)
print("\nmedian losses, arm by arm, at the iterations read; iterations done")
for (t, a), n in counts.items():
    rs = [r for (tt, aa, _), r in rows.items() if (tt, aa) == (t, a)]
    its = [i for i in (10, 30, 100, 300, 1000) if f"loss{i}" in rs[0]]
    print(t, a, n, *[f"{np.median([r[f'loss{i}'] for r in rs]):.3g}" for i in its],
          "v0 %.2f to %.2f" % (min(r["v0"] for r in rs), max(r["v0"] for r in rs)),
          "n_iter", min(r["n_iter"] for r in rs))
