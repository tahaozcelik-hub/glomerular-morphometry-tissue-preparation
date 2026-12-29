"""Checks added after the primary result was known (reported as post hoc)."""
import glob
import json

import numpy as np
import pandas as pd

from sections import PRED, RES
from tcga_analysis import line

R = [r for r in (json.load(open(f)) for f in glob.glob(PRED + "/tcga_scan/*.json")) if r["status"] == "measured"]


def run(name, lo=4., hi=1e9, none=True, n=10, amin=6000, amax=1e9, stat=np.mean, keep=None):
    v = []
    for r in R:
        o, z = np.array(r["ffpe_measured"], float).reshape(-1, 2), np.array(r["frozen_measured"], float)
        if keep is not None and not keep(r):
            continue
        m = (o[:, 1] >= lo) & (o[:, 1] < hi) | (np.isnan(o[:, 1]) & none)
        c = lambda x: x[(x >= amin) & (x < amax)]  # noqa: E731
        a, b = c(o[m, 0]), c(z)
        if len(a) >= n and len(b) >= n:
            v.append(np.log(stat(a) / stat(b)))
    return line(name, v)


L = [run("primary")]
L += [run(f"distance {a}-{b} mm", a, b, False) for a, b in ((.01, 1), (1, 2), (2, 4), (4, 6), (6, 9), (9, 99))]
L += [run("tumour present, >= 4 mm", none=False), run("no tumour area in slide", 1e8, 1e9, True)]
L += [run(f">= {n} outlines per side", n=n) for n in (20, 30, 50)]
L += [run(f"outlines >= {a}", amin=a) for a in (8000, 10000, 12000)] + [run("outlines < 60000", amax=60000)]
L += [run(f"{q}th percentile", stat=lambda x, q=q: np.percentile(x, q)) for q in (75, 90)]
L += [run("tumour share < 0.5", keep=lambda r: r["tumour_share"] < .5)]
t = pd.DataFrame(L)
t.to_csv(RES + "/tcga_sensitivity.csv", index=False, float_format="%.7g")
print(t.round(3).to_string())
# scale and sampling
d = pd.read_csv(RES + "/tcga_full_patients.csv")
e = d.dropna(subset=["far_mean"])
print(e[["ffpe_um", "frozen_um"]].round(2).value_counts().head(8))
print(e.sort_values("far_mean")[["patient", "n_far", "n_frozen", "far_mean_area", "frozen_mean", "far_mean", "tumour_share"]].round(2).iloc[np.r_[0:10, -7:0]].to_string())
