"""Summary of the adaptation experiment from scores.csv. Unit = donor (runs averaged within section, sections within donor).

usage: python fewshot_stats.py [cap 0|1]     only folds present for every compared variant are used
"""
import itertools
import sys

import numpy as np
import pandas as pd

from sections import RES

cap = int(sys.argv[1]) if len(sys.argv) > 1 else 1
r = pd.read_csv(RES + "/scores.csv", dtype={"donor": str})
r = r[(r.cap == cap) & (r.fold >= 0)].copy()
r["test"] = np.where(r.prep == "FFPE", "FFPE", np.where(r.set == "discovery", "frozen A", "frozen B"))
for c in ("n", "area", "mgv"):
    r["abs_" + c] = r[f"err_{c}_pct"].abs()
M = ["recall", "precision", "f1", "err_n_pct", "err_area_pct", "err_mgv_pct", "abs_n", "abs_area", "abs_mgv"]
print("runs", r.groupby(["model", "k"]).apply(lambda g: g[["fold", "subset"]].drop_duplicates().shape[0]).to_dict())
K = ["model", "k", "test", "donor"]
s = r.groupby(K + ["id"])[M].mean().groupby(K).mean()
t = s.groupby(K[:3]).mean()
t["donors"], t["worst_recall"] = s.groupby(K[:3]).size(), s.groupby(K[:3]).recall.min()
t.to_csv(f"{RES}/fewshot_summary_cap{cap}.csv", float_format="%.4g")
print(t.round(2).to_string())
print("\nchange against the FFPE-only model on the same donors; exact sign-flip P")
b = s.loc["base", 0]
for (v, k, te), g in s.groupby(K[:3]):
    if v == "base":
        continue
    a, c = g.droplevel([0, 1, 2]), b.loc[te]
    j, o = a.index.intersection(c.index), []
    F = np.array(list(itertools.product([1, -1], repeat=len(j))))
    for m in ("recall", "abs_n", "abs_mgv"):
        d = (a.loc[j, m] - c.loc[j, m]).values
        o.append(f"{m} {d.mean():+.3f} P={np.mean(np.abs(F @ d) >= abs(d.sum()) - 1e-9):.3f}")
    print(v, k, te, len(j), "donors |", " | ".join(o))
