"""Score every stored prediction with one matching rule, raw and with an upper size limit.

The limit (125,000 µm², a circle of 400 µm diameter) lies above the largest of all manual outlines (88,213 µm²).
"""
import glob
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from measure import compare
from sections import PRED, RES, area, table

CAP = 125_000
T = table().set_index("id")


def score(job):
    f, meta = job
    r = T.loc[meta["id"]]
    P = [np.array(p) for p in json.load(open(f))]
    ok = [p for p in P if area(p) * r.px_um ** 2 <= CAP]
    base = dict(meta, donor=r.donor, prep=r.prep, px_um=r.px_um, set=r.set, n_over=len(P) - len(ok))
    return [dict(base, cap=c, **compare(meta["id"], r.px_um, Q)) for c, Q in ((0, P), (1, ok))]


if __name__ == "__main__":
    jobs = []
    for m in ("FFPE-only", "frozen-only", "mixed"):
        jobs += [(f, dict(model=m, fold=-1, subset=0, k=0, id=os.path.basename(f)[:-5])) for f in glob.glob(f"{PRED}/{m}/*.json")]
    for f in glob.glob(PRED + "/fs/*.json"):
        v, a, s, k, i = re.match(r"(.+)_f(\d)_s(\d)_k(\d)_(\w+)\.json", os.path.basename(f)).groups()
        jobs.append((f, dict(model=v, fold=int(a), subset=int(s), k=int(k), id=i)))
    with ProcessPoolExecutor(8) as ex:
        d = pd.DataFrame([x for r in ex.map(score, jobs, chunksize=4) for x in r])
    d.to_csv(RES + "/scores.csv", index=False)
    e = d[(d.model.isin(["FFPE-only", "frozen-only", "mixed"]))]
    print(len(jobs), "predictions; outlines over the limit:", d[d.cap == 0].groupby("model").n_over.sum().to_dict())
    print(e.groupby(["cap", "model", "prep", "donor"])[["recall", "precision", "err_n_pct", "err_area_pct", "err_mgv_pct"]].mean()
          .groupby(["cap", "model", "prep"]).mean().round(3).to_string())
