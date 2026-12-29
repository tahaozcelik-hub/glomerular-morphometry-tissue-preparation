"""Fixed measuring rule of the full TCGA scan (written after the pilot, before any further patient was read).

Tumour map: Phikon tiles + logistic regression trained on pilot FFPE slides only. A patient counts when both slides have
>= MIN_N outlines of >= MIN_A µm² and, in the FFPE slide, these lie outside tumour and >= FAR mm from it.
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from sections import PRED, RES, WORK_DIR, area

MIN_A, MIN_N, FAR, TILE = 6000, 10, 4.0, 224
BAD = ["TCGA-A4-A5Y0", "TCGA-B0-4844", "TCGA-B8-4143", "TCGA-KL-8332"]     # pilot: FFPE detections were vessels/tumour (visual check)


def training():
    s = pd.read_csv(RES + "/tcga_sections_mixed.csv").pivot(index="patient", columns="prep", values="n")
    good = [p for p in s.index[(s >= 10).all(axis=1)] if p not in BAD]
    X, Y, G, rng = [], [], [], np.random.default_rng(0)
    for f in sorted(glob.glob(WORK_DIR + "/tcga_emb/*_FFPE.npz")):
        p, z = os.path.basename(f)[:-9], np.load(f, allow_pickle=True)
        if p in good:
            j, y = np.flatnonzero(z["dist"] <= 200), 0
        elif p in BAD or s.FFPE[p] < 5:
            j, y = np.flatnonzero(z["dist"] > 2000), 1
        else:
            continue
        j = rng.choice(j, min(len(j), 300), replace=False)
        X.append(z["emb"][j].astype(np.float32)); Y.append(np.full(len(j), y)); G.append(np.full(len(j), p))
    return tuple(map(np.concatenate, (X, Y, G)))


def fit(X, Y):
    sc = StandardScaler().fit(X)
    return sc, LogisticRegression(C=.01, max_iter=500, class_weight="balanced").fit(sc.transform(X), Y)


def tumour_mm(model, emb, yx):
    """Distance in mm to the nearest tumour area for every tile position (nan = no tumour found)."""
    sc, c = model
    M = np.zeros(tuple(yx.max(0) + 1))
    T = np.zeros_like(M)
    M[tuple(yx.T)], T[tuple(yx.T)] = c.predict_proba(sc.transform(emb.astype(np.float32)))[:, 1], 1
    sm = ndi.uniform_filter(M, 3) / np.maximum(ndi.uniform_filter(T, 3), 1e-6)
    t = ndi.binary_opening((sm > .5) & (T > 0), np.ones((3, 3)))
    return t, (ndi.distance_transform_edt(~t) * TILE / 1000 if t.any() else np.full(M.shape, np.nan))


def outlines(P, D=None):
    """area and distance of the outlines that count."""
    r = []
    for p in map(np.asarray, P):
        a = area(p)
        if a < MIN_A:
            continue
        mm = np.nan
        if D is not None:
            x, y = ((p.min(0) + p.max(0)) / 2 / TILE).astype(int)
            mm = D[min(y, D.shape[0] - 1), min(x, D.shape[1] - 1)]
        r.append((a, mm))
    return np.array(r).reshape(-1, 2)


if __name__ == "__main__":          # patient-held-out application to the pilot
    import json
    X, Y, G = training()
    s = pd.read_csv(RES + "/tcga_sections_mixed.csv").pivot(index="patient", columns="prep", values="n")
    R = []
    for p in s.index[(s.FFPE >= 10)]:
        z = np.load(f"{WORK_DIR}/tcga_emb/{p}_FFPE.npz", allow_pickle=True)
        _, D = tumour_mm(fit(X[G != p], Y[G != p]), z["emb"], z["yx"])
        g = lambda k: json.load(open(f"{PRED}/tcga_mixed/{p}_{k}.json"))["polys"]  # noqa: E731
        o, f = outlines(g("FFPE"), D), outlines(g("frozen"))
        far = o[(o[:, 1] >= FAR) | np.isnan(o[:, 1])]
        near = o[(o[:, 1] > 0) & (o[:, 1] < 2)]
        e = lambda v, k: 100 * (k(v[:, 0]) / k(f[:, 0]) - 1) if len(v) >= MIN_N and len(f) >= MIN_N else np.nan  # noqa: E731
        R.append(dict(patient=p, bad=p in BAD, n=len(o), outside=int((o[:, 1] != 0).sum()), far=len(far), near=len(near), frozen=len(f),
                      far_mean=e(far, np.mean), far_median=e(far, np.median), near_mean=e(near, np.mean)))
    r = pd.DataFrame(R)
    print(r.round(1).to_string())
    for c in ("far_mean", "far_median", "near_mean"):
        v = np.log(1 + r[c].dropna() / 100)
        print(c, len(v), "%.1f%% sd %.3f" % (100 * np.expm1(v.mean()), v.std()))
