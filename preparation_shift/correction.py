"""Is a fixed FFPE->frozen factor transportable? Leave-one-donor-out prediction, section choice, block variation, depth."""
import itertools
import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from scipy.spatial import cKDTree

from sections import RES, ZEN, area, polys, table

s = pd.read_csv(RES + "/manual_sections30.csv", dtype={"donor": str})
D = [d for d, g in s.groupby("donor") if g.prep.nunique() == 2]
pc = lambda v: 100 * (np.exp(v) - 1)  # noqa: E731

print("== leave-one-donor-out correction (error of the FFPE value as an estimate of the donor's frozen value)")
rows = []
for c in ("mean", "mgv", "density"):
    y = s[s.donor.isin(D)].assign(y=lambda d: np.log(d[c])).groupby(["donor", "prep"]).y.mean().unstack()
    d = y.FFPE - y.frozen
    for k in D:
        f = d.drop(k).mean()
        rows.append(dict(metric=c, donor=k, factor=np.exp(-f), raw_err=pc(d[k]), corrected_err=pc(d[k] - f)))
r = pd.DataFrame(rows)
r.to_csv(RES + "/correction_lodo.csv", index=False, float_format="%.4g")
print(r.round(2).to_string())
q = r.assign(a=r.raw_err.abs(), b=r.corrected_err.abs())
print(q.groupby("metric")[["a", "b"]].agg(["mean", "median", "max"]).round(1))
for c, g in q.groupby("metric"):
    d = np.log1p(g.raw_err / 100)
    n = len(d)
    h = stats.t.ppf(.975, n - 1) * d.std() * np.sqrt(1 + 1 / n)
    print(c, "prediction interval (95) of the effect in a new donor:", round(pc(d.mean() - h), 1), round(pc(d.mean() + h), 1))

print("== every way of taking one section per donor and preparation")
for c in ("mean", "mgv", "density"):
    L = [[np.log(a / b) for a in s[(s.donor == d) & (s.prep == "FFPE")][c] for b in s[(s.donor == d) & (s.prep == "frozen")][c]] for d in D]
    E = np.array([np.mean(v) for v in itertools.product(*L)])
    P = np.array([np.mean([abs(np.mean(np.array(v) * k)) >= abs(np.mean(v)) - 1e-12 for k in itertools.product([1, -1], repeat=len(D))])
                  for v in itertools.product(*L)])
    print(c, len(E), "choices; effect", pc(E).min().round(1), "to", pc(E).max().round(1), "; share P<0.05", (P < .05).mean().round(2))

print("== same donor, same preparation, different block")
for (d, p), g in s.groupby(["donor", "prep"]):
    if len(g) > 1:
        print(d, p, "area", g["mean"].round(0).tolist(), "CV%.1f%%" % (100 * g["mean"].std() / g["mean"].mean()), "density", g.density.round(2).tolist())

print("== depth: distance of each glomerulus to the annotated medulla")
rows = []
for t in table().itertuples():
    M = []
    for f in json.load(open(f"{ZEN}/{t.id}-anatomical-structure.json")):
        if "medulla" in f["properties"]["classification"]["name"].lower() or "stripe" in f["properties"]["classification"]["name"].lower():
            g = f["geometry"]
            for ring in ([g["coordinates"][0]] if g["type"] == "Polygon" else [v[0] for v in g["coordinates"]]):
                q = np.asarray(ring, float)
                q = np.vstack([q, q[:1]]) * t.px_um
                for a, b in zip(q[:-1], q[1:]):
                    M.append(a + (b - a) * np.linspace(0, 1, max(int(np.hypot(*(b - a)) / 50), 1), endpoint=False)[:, None])
    if not M:
        continue
    P = [p * t.px_um for p in polys(t.id)]
    dist, _ = cKDTree(np.vstack(M)).query(np.array([(p.min(0) + p.max(0)) / 2 for p in P]))
    rows += [dict(id=t.id, donor=t.donor, prep=t.prep, area=area(p), depth=v / 1000) for p, v in zip(P, dist)]
g = pd.DataFrame(rows)
g.to_csv(RES + "/glomerulus_depth.csv", index=False, float_format="%.5g")
print(g.groupby(["donor", "prep"]).depth.median().unstack().round(2))
h = g[g.donor.isin(D)].assign(y=lambda d: np.log(d.area), ffpe=lambda d: (d.prep == "FFPE") * 1.)
h = h[h.groupby("donor").prep.transform("nunique") == 2]
for f in ("y ~ ffpe + C(donor)", "y ~ ffpe + C(donor) + depth"):
    m = smf.ols(f, h).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(h.id)[0]})
    c = m.conf_int().loc["ffpe"]
    print(f, h.donor.nunique(), "donors:", [round(pc(v), 1) for v in (m.params.ffpe, c[0], c[1])],
          "depth %/mm", round(pc(m.params["depth"]), 1) if "depth" in m.params else "")
