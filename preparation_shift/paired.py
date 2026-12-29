"""Main paired analysis on the manual outlines: every donor with annotated frozen and FFPE sections, no exclusions."""
import itertools

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from sections import RES, area, cortex_mm2, polys, regions, table
from matplotlib.path import Path


def glomeruli():
    rows = []
    for r in table().itertuples():
        R = [Path(q) for q in regions(r.id)]
        for p in polys(r.id):
            if any(q.contains_point((p.min(0) + p.max(0)) / 2) for q in R):
                rows.append(dict(id=r.id, donor=r.donor, prep=r.prep, px_um=r.px_um, set=r.set, area=area(p) * r.px_um ** 2))
    return pd.DataFrame(rows)


def paired(s, col, donors, weights=None):
    """Donor means of log section values; donor is the unit. Exact sign-flip P."""
    y = s[s.donor.isin(donors)].assign(y=lambda d: np.log(d[col])).groupby(["donor", "prep"]).y.mean().unstack()
    d = (y.FFPE - y.frozen).values
    t = stats.ttest_1samp(d, 0).confidence_interval()
    f = np.array([np.mean(d * np.array(k)) for k in itertools.product([1, -1], repeat=len(d))])
    pc = lambda v: 100 * (np.exp(v) - 1)  # noqa: E731
    return dict(metric=col, n=len(d), n_neg=int((d < 0).sum()), effect=pc(d.mean()), lo=pc(t.low), hi=pc(t.high),
                p=np.mean(np.abs(f) >= abs(d.mean()) - 1e-12)), dict(zip(y.index, pc(d).round(1)))


if __name__ == "__main__":
    g = glomeruli()
    g.to_csv(RES + "/manual_glomeruli30.csv", index=False, float_format="%.5g")
    s = g.groupby(["id", "donor", "prep", "px_um", "set"]).area.agg(["size", "mean", "median"]).reset_index()
    s["cortex"] = [cortex_mm2(i, p) for i, p in zip(s.id, s.px_um)]
    s["density"] = s["size"] / s.cortex
    s["mgv"] = 1.382 / 1.01 * s["mean"] ** 1.5 / 1e6
    s["area_fraction"] = s["size"] * s["mean"] / 1e6 / s.cortex
    s.to_csv(RES + "/manual_sections30.csv", index=False, float_format="%.5g")
    both = s.groupby("donor").prep.nunique()
    D = both[both == 2].index.tolist()
    out = []
    sets = {"all paired donors": D, "without 67548": [d for d in D if d != "67548"],
            "discovery sections only": [d for d in D if not d.startswith("VAN")]}
    for lab, ds in sets.items():
        q = s[s.set == "discovery"] if lab.startswith("disc") else s
        for c in ("mean", "median", "mgv", "density", "area_fraction"):
            a, d = paired(q, c, ds)
            out.append(dict(analysis=lab, **a))
            if lab.startswith("all"):
                print(c, d)
    o = pd.DataFrame(out)
    o.to_csv(RES + "/manual_paired.csv", index=False, float_format="%.7g")
    print(o.round(3).to_string())
    h = g[g.donor.isin(D)].assign(y=lambda d: np.log(d.area), ffpe=lambda d: (d.prep == "FFPE") * 1.)
    for lab, x in (("all", h), ("no 67548", h[h.donor != "67548"])):
        m = smf.mixedlm("y ~ ffpe", x, groups=x.donor, re_formula="~ffpe", vc_formula={"sec": "0+C(id)"}).fit()
        c = m.conf_int().loc["ffpe"]
        print("mixed", lab, [round(100 * (np.exp(v) - 1), 1) for v in (m.params.ffpe, c[0], c[1])], "p", round(m.pvalues.ffpe, 4), m.converged,
              "donor-slope sd", round(float(np.sqrt(m.cov_re.iloc[1, 1])), 3), "section sd", round(float(np.sqrt(m.vcomp[0])), 3))
    # frozen sections from different blocks of one donor
    print(s[s.donor.isin(D)].sort_values(["donor", "prep"]).round(2).to_string())
