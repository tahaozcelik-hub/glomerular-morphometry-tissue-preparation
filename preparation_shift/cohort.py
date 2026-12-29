"""Frozen cohort (35 donors) after two corrections: the 10 discovery donors are measured by the model that never saw them,
and the dark scan border of afa5e8098 no longer counts as cortex. Models as in cohort_analysis.py."""
import pandas as pd

from sections import RES

import cohort_analysis as ca  # noqa: E402

s = ca.sections()
r = pd.read_csv(RES + "/scores.csv")
r = r[(r.model == "mixed") & (r.cap == 1)].set_index("id")
k = s.source.eq("Kaggle") & s.img_id.isin(r.index)
old = s.copy()
for a, b in (("n_glom", "pred_n"), ("cortex_mm2", "cortex_mm2"), ("glom_density_mm2", "pred_density")):
    s.loc[k, a] = r.loc[s.img_id[k], b].values
s["mgv_um3"] = s.mgv_um3.astype(float)
s.loc[k, "mgv_um3"] = r.loc[s.img_id[k], "pred_mgv"].values * 1e6
f = s[k & s.prep.eq("fresh_frozen")]
print(pd.DataFrame(dict(id=f.img_id, donor=f.donor, d0=old.glom_density_mm2[f.index], d1=f.glom_density_mm2, m0=old.mgv_um3[f.index] / 1e6, m1=f.mgv_um3 / 1e6)).round(2).to_string())
ca.sections = lambda: s
ca.RES = RES
ca.main()
