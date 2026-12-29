"""Analysis of the full TCGA scan, exactly as fixed in metadata/tcga_protocol.md. Effect = FFPE relative to frozen, unit = patient."""
import glob
import json

import numpy as np
import pandas as pd
from scipy import stats

from sections import PRED, RES
from tcga_rule import FAR, MIN_N

pc = lambda v: 100 * np.expm1(v)  # noqa: E731


def line(name, v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    n = len(v)
    if n < 3:
        return dict(analysis=name, n=n)
    rng = np.random.default_rng(0)
    null = np.abs((rng.choice([-1., 1.], size=(100_000, n)) @ v)) >= abs(v.sum()) - 1e-9
    h = stats.t.ppf(.975, n - 1) * v.std(ddof=1) / n ** .5
    return dict(analysis=name, n=n, smaller=int((v < 0).sum()), effect=pc(v.mean()), lo=pc(v.mean() - h), hi=pc(v.mean() + h),
                median=pc(np.median(v)), sd=v.std(ddof=1), p=(null.sum() + 1) / 100_001)


def patients():
    R = []
    for f in sorted(glob.glob(PRED + "/tcga_scan/*.json")):
        r = json.load(open(f))
        if r["status"] != "measured":
            continue
        o, z = np.array(r["ffpe_measured"], float).reshape(-1, 2), np.array(r["frozen_measured"], float)
        g = dict(far=o[(o[:, 1] >= FAR) | np.isnan(o[:, 1]), 0], near=o[(o[:, 1] > 0) & (o[:, 1] < 2), 0], out=o[o[:, 1] != 0, 0])
        d = dict(patient=r["patient"], project=r["project"], site=r["patient"][5:7], tumour_share=r["tumour_share"], n_frozen=len(z),
                 ffpe_um=r["FFPE"]["level_um"], frozen_um=r["frozen"]["level_um"], frozen_mean=z.mean())
        for k, a in g.items():
            ok = len(a) >= MIN_N and len(z) >= MIN_N
            d.update({f"n_{k}": len(a), f"{k}_mean_area": a.mean() if len(a) else np.nan,
                      f"{k}_mean": np.log(a.mean() / z.mean()) if ok else np.nan,
                      f"{k}_median": np.log(np.median(a) / np.median(z)) if ok else np.nan})
        d["near_far"] = np.log(g["near"].mean() / g["far"].mean()) if min(len(g["near"]), len(g["far"])) >= MIN_N else np.nan
        R.append(d)
    return pd.DataFrame(R)


if __name__ == "__main__":
    d = patients()
    d.to_csv(RES + "/tcga_full_patients.csv", index=False, float_format="%.5g")
    L = [line("PRIMARY mean area, FFPE >= 4 mm", d.far_mean), line("median area, FFPE >= 4 mm", d.far_median),
         line("mean area, FFPE < 2 mm", d.near_mean), line("median area, FFPE < 2 mm", d.near_median),
         line("near against far, same FFPE slide", d.near_far), line("mean area, all outside tumour", d.out_mean)]
    L += [line("primary, " + k, g.far_mean) for k, g in d.groupby("project")]
    L += [line("primary, site " + k, g.far_mean) for k, g in d.groupby("site") if g.far_mean.notna().sum() >= 5]
    s = d.dropna(subset=["far_mean"]).groupby("site").far_mean.mean()
    L.append(line("primary, one value per site", s))
    t = pd.DataFrame(L)
    t.to_csv(RES + "/tcga_full.csv", index=False, float_format="%.7g")
    print(t.round(3).to_string())
    print(d[["n_far", "n_near", "n_out", "n_frozen", "frozen_mean", "far_mean_area", "near_mean_area"]].describe().round(0).to_string())
