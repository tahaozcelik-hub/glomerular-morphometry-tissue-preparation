"""Does a model reproduce the manual FFPE-frozen difference in donors it never saw? Unit = donor with both preparations in test."""
import itertools
import sys

import numpy as np
import pandas as pd

from sections import RES

cap = int(sys.argv[1]) if len(sys.argv) > 1 else 1
r = pd.read_csv(RES + "/scores.csv", dtype={"donor": str})
r = r[(r.cap == cap) & (r.fold >= 0)]
out = []
for m in ("area", "mgv", "density"):
    x = r.assign(man=np.log(r[f"man_{m}"]), pred=np.log(r[f"pred_{m}"]))
    g = x.groupby(["model", "k", "fold", "subset", "donor", "prep"])[["man", "pred"]].mean().unstack()
    e = pd.DataFrame({q: g[q].FFPE - g[q].frozen for q in ("man", "pred")}).dropna()
    e["metric"] = m
    out.append(e.reset_index())
e = pd.concat(out)
e.to_csv(RES + "/effect_recovery.csv", index=False)
d = e.groupby(["metric", "model", "k", "donor"])[["man", "pred"]].mean().reset_index()
base = d[d.model == "base"].set_index(["metric", "donor"])
for (m, v, k), g in d.groupby(["metric", "model", "k"]):
    g = g.set_index("donor")
    b = base.loc[m].loc[g.index]
    er, eb = (g.pred - g.man).abs(), (b.pred - b.man).abs()
    F = np.array(list(itertools.product([1, -1], repeat=len(g))))
    dd = (er - eb).values
    print(f"{m:8s}{v:12s} k={k} donors {len(g)} | manual {100*np.expm1(g.man.mean()):+6.1f}%  model {100*np.expm1(g.pred.mean()):+6.1f}%  "
          f"FFPE-only {100*np.expm1(b.pred.mean()):+6.1f}% | mean abs error of the effect {100*er.mean():5.1f} vs {100*eb.mean():5.1f} points, "
          f"P={np.mean(np.abs(F @ dd) >= abs(dd.sum()) - 1e-9):.3f}")
