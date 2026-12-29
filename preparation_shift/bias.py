"""What a preparation-specific model does to the measured preparation effect."""
import itertools

import numpy as np
import pandas as pd
from scipy import stats

from sections import RES

r = pd.read_csv(RES + "/existing_models.csv", dtype={"donor": str})
pc = lambda v: 100 * (np.exp(v) - 1)  # noqa: E731
print("sections per model", r.groupby("model").size().to_dict())
cols = ["recall", "precision", "f1", "err_n_pct", "err_density_pct", "err_area_pct", "err_mgv_pct", "matched_area_ratio", "missed_area_ratio"]
# donors are the unit: average sections within donor first
d = r.groupby(["model", "prep", "donor"])[cols].mean()
print(d.groupby(["model", "prep"]).agg(["mean"]).round(3).to_string())
print(d.groupby(["model", "prep"])[["recall", "err_n_pct", "err_area_pct", "err_mgv_pct"]].agg(["median", "min", "max"]).round(2).to_string())
out = []
for m, g in list(r.groupby("model")) + [("manual", r[r.model == r.model.iloc[0]])]:
    for c in ("density", "area", "mgv"):
        y = g.assign(y=np.log(g[("man_" if m == "manual" else "pred_") + c])).groupby(["donor", "prep"]).y.mean().unstack().dropna()
        e = (y.FFPE - y.frozen).values
        ci = stats.t.interval(.95, len(e) - 1, e.mean(), stats.sem(e))
        f = [abs(np.mean(e * np.array(s))) for s in itertools.product([1, -1], repeat=len(e))]
        out.append(dict(outlines=m, metric=c, donors=len(e), effect=pc(e.mean()), lo=pc(ci[0]), hi=pc(ci[1]),
                        p=np.mean(np.array(f) >= abs(e.mean()) - 1e-12)))
o = pd.DataFrame(out)
o.to_csv(RES + "/effect_by_model.csv", index=False, float_format="%.4g")
print(o.round(3).to_string())
