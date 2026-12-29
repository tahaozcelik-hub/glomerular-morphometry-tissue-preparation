"""Analysis of the blinded review completed as one joint consensus reading by two histologists (no inter-reader agreement exists).

Reports completeness, repeatability on the hidden repeats, agreement of the drawn capsule with the reference outline, and the
preparation effect with the donor as unit (mean of glomeruli within donor and preparation; exact sign-flip test).
"""
import itertools
import json

import numpy as np
import pandas as pd

from matching import iou
from sections import RES, WORK_DIR, area, polys, table


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    c = np.union1d(a, b)
    po = np.mean(a == b)
    pa, pb = (np.array([np.mean(v == k) for k in c]) for v in (a, b))
    pe, q = (pa * pb).sum(), (pa + pb) / 2
    ac = (q * (1 - q)).sum() / max(len(c) - 1, 1)
    return po, (po - pe) / (1 - pe) if pe < 1 else np.nan, (po - ac) / (1 - ac)      # agreement, Cohen kappa, Gwet AC1


def poly_area(p):
    x, y = np.asarray(p, float).T
    return .5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def signflip(d):
    d = np.asarray(d, float)
    f = [abs(np.mean(d * np.array(s))) for s in itertools.product([1, -1], repeat=len(d))]
    return np.mean(np.array(f) >= abs(d.mean()) - 1e-12)


PX, SIDE = 1.0, 400      # the form stores coordinates in µm, field 400 µm
T = table().set_index("id")
s = pd.read_csv(WORK_DIR + "/review/key.csv", dtype={"donor": str})
j = json.load(open(WORK_DIR + "/review/answers_B.json", encoding="utf8"))
v = s.case_B.map(j["answers"])
for k in ("evaluable", "category", "artefact", "confidence"):
    s[k] = [x.get(k) for x in v]
s["sec"] = [(x["t1"] - x["t0"]) / 1000 if x.get("t0") and x.get("t1") else np.nan for x in v]
s["t0"] = [x.get("t0") for x in v]
P = {k: [np.array(x[k], float) if x.get(k + "_done") and len(x.get(k, [])) > 3 else None for x in v] for k in ("capsule", "tuft")}
for k in P:
    s[k] = [poly_area(p) * PX ** 2 if p is not None else np.nan for p in P[k]]
ref, ov, inside = [], [], []
for r, c, t in zip(s.itertuples(), P["capsule"], P["tuft"]):
    q = polys(r.img_id)[r.glom]
    f = T.px_um[r.img_id]
    ref.append(area(q) * f ** 2)
    z = (q - (q.min(0) + q.max(0)) / 2) * f / PX + SIDE / 2
    ov.append(iou(c, z) if c is not None else np.nan)
s["ref"], s["iou"] = ref, ov
s.drop(columns=["case_A", "case_B"]).to_csv(RES + "/reader_consensus.csv", index=False)
m, w = s[~s.repeat], s[s.repeat].merge(s[~s.repeat], on=["donor", "prep", "img_id", "glom"], suffixes=("_2", "_1"))
print("answered", s.evaluable.notna().sum(), "of", len(s), "| missing category", s.category.isna().sum(), "| outlines", s.capsule.notna().sum(), s.tuft.notna().sum(), "of", s.draw.sum())
u = s.sort_values("t0")
print("seconds per case: median %.0f, IQR %.0f-%.0f, under 3 s: %d; session %.0f min" % (*s.sec.quantile([.5, .25, .75]), (s.sec < 3).sum(), (u.t0.max() - u.t0.min()) / 6e4))
for k in ("evaluable", "category", "artefact", "confidence"):
    print("\n", pd.crosstab(m[k].fillna("-"), m.prep).to_string(), "\n repeat agreement %.2f, kappa %.2f, AC1 %.2f (n=%d)" % (*kappa(w[k + "_1"].astype(str), w[k + "_2"].astype(str)), len(w)))
print()
for lab, k, x in (("not fully evaluable", "evaluable", ["partial", "no"]), ("any lesion", "category", ["ischaemic", "segmental", "global"]),
                  *[(f"category {c}", "category", [c]) for c in m.category.dropna().unique()],
                  ("any artefact", "artefact", [c for c in m.artefact.dropna().unique() if c != "none"]),
                  *[(f"artefact {c}", "artefact", [c]) for c in m.artefact.dropna().unique() if c != "none"]):
    y = m.assign(y=m[k].isin(x) * 1.).groupby(["donor", "prep"]).y.mean().unstack()
    print(f"{lab}: frozen {y.frozen.mean():.2f}, FFPE {y.FFPE.mean():.2f}, donors higher in frozen {(y.frozen > y.FFPE).sum()}, lower {(y.frozen < y.FFPE).sum()}, P {signflip(y.frozen - y.FFPE):.3f}")
c = m[m.draw & m.capsule.notna()].copy()
r = np.log(c.capsule / c.ref)
print("\ncapsule vs reference: IoU median %.2f (min %.2f), area %+.1f%% (SD %.1f%%)" % (c.iou.median(), c.iou.min(), 100 * np.expm1(r.mean()), 100 * r.std()), c.groupby("prep").iou.median().round(2).to_dict(),
      {k: round(100 * np.expm1(g.mean()), 1) for k, g in r.groupby(c.prep)})
c["bad"] = c.tuft >= c.capsule
print("tuft not smaller than capsule:", c.bad.sum())
c["tuft_fraction"], c["space"] = c.tuft / c.capsule, c.capsule - c.tuft
for k in ("ref", "capsule", "tuft", "space"):
    y = np.log(c[~c.bad].dropna(subset=["tuft"]).groupby(["donor", "prep"])[k].mean()).unstack().dropna()
    d = y.FFPE - y.frozen
    print(f"{k}: FFPE vs frozen {100*np.expm1(d.mean()):+.1f}% in {len(d)} donors, smaller in {(d < 0).sum()}, P {signflip(d):.3f}")
y = c[~c.bad].groupby(["donor", "prep"]).tuft_fraction.mean().unstack().dropna()
print("tuft fraction: frozen %.2f, FFPE %.2f, P %.3f" % (y.frozen.mean(), y.FFPE.mean(), signflip(y.FFPE - y.frozen)))
print(y.round(2))
f = m[m.evaluable == "full"]
y = f.assign(y=f.category.isin(["ischaemic", "segmental", "global"]) * 1.).groupby(["donor", "prep"]).y.mean().unstack().dropna()
print("lesion among fully evaluable: frozen %.2f, FFPE %.2f, P %.3f (%d donors)" % (y.frozen.mean(), y.FFPE.mean(), signflip(y.frozen - y.FFPE), len(y)))
print("per-donor not fully evaluable\n", m.assign(y=m.evaluable.isin(["partial", "no"]) * 1.).groupby(["donor", "prep"]).y.mean().unstack())
print("unanswered", s[s.evaluable.isna()].case_B.tolist(), "missing drawing", s[s.draw & s.capsule.isna()].case_B.tolist())
