"""One added frozen donor against label-free colour matching, on the same held-out donors (exact sign-flip test)."""
import itertools

import numpy as np
import pandas as pd

from sections import RES


def p(d):
    F = np.array(list(itertools.product([1, -1], repeat=len(d))))
    return np.mean(np.abs(F @ d) >= abs(d.sum()) - 1e-9)


r = pd.read_csv(RES + "/scores.csv", dtype={"donor": str})
r = r[(r.cap == 1) & (r.fold >= 0)]
r["count_error"], r["area_error"] = r.err_n_pct.abs(), r.err_area_pct.abs()
M = ["recall", "precision", "f1", "count_error", "area_error"]
s = r.groupby(["model", "k", "prep", "donor", "id"])[M].mean().groupby(level=[0, 1, 2, 3]).mean()
for prep in ("frozen", "FFPE"):
    a, b = s.loc["ft", 1, prep], s.loc["reinhard", 0, prep]
    for m in M:
        d = (a[m] - b[m]).values
        print(f"{prep:7s}{m:12s} n={len(d)} one donor {a[m].mean():.3f} (worst {a[m].min():.2f}/{a[m].max():.2f})  colour {b[m].mean():.3f} "
              f"(worst {b[m].min():.2f}/{b[m].max():.2f})  diff {d.mean():+.3f} P={p(d):.3f}")
e = pd.read_csv(RES + "/effect_recovery.csv", dtype={"donor": str})
e = e.groupby(["metric", "model", "k", "donor"])[["man", "pred"]].mean()
e["err"] = (e.pred - e.man).abs() * 100
for m in ("density", "area", "mgv"):
    a, b = e.loc[m, "ft", 1].err, e.loc[m, "reinhard", 0].err
    print(m, f"effect error {a.mean():.1f} vs {b.mean():.1f} points, P={p((a - b).values):.3f}", (a - b).round(1).to_dict())
