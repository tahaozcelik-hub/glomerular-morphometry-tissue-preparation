"""Detection and morphometry of predicted outlines against the manual outlines of the same section."""
import functools

import numpy as np
from matplotlib.path import Path

from sections import area, cortex_mm2, polys, regions

from matching import match

BETA_D = 1.382 / 1.01


def in_cortex(P, img_id):
    R = [Path(r) for r in regions(img_id)]
    return [p for p in P if any(r.contains_point((p.min(0) + p.max(0)) / 2) for r in R)]


@functools.lru_cache(None)
def reference(img_id, px):
    return in_cortex(polys(img_id), img_id), cortex_mm2(img_id, px)


def morph(P, px, cx):
    a = np.array([area(p) for p in P]) * px ** 2
    if not len(a):
        return dict(n=0, density=0., area=np.nan, mgv=np.nan)
    return dict(n=len(a), density=len(a) / cx, area=a.mean(), mgv=BETA_D * a.mean() ** 1.5 / 1e6)


def compare(img_id, px, pred):
    man, cx = reference(img_id, px)
    pred = in_cortex(pred, img_id)
    pr = match([p * px for p in man], [p * px for p in pred]) if pred else []
    tp, m, q = len(pr), morph(man, px, cx), morph(pred, px, cx)
    out = dict(recall=tp / len(man), precision=tp / max(len(pred), 1), f1=2 * tp / (len(man) + len(pred)), cortex_mm2=cx)
    a = np.array([area(p) for p in man])
    hit = np.zeros(len(man), bool)
    hit[[i for i, _, _ in pr]] = True
    out["missed_area_ratio"] = a[~hit].mean() / a.mean() if (~hit).any() else np.nan
    # size error of the matched outlines alone, i.e. without the selection caused by missed glomeruli
    out["matched_area_ratio"] = np.mean([area(pred[j]) for _, j, _ in pr]) / np.mean([area(man[i]) for i, _, _ in pr]) if tp else np.nan
    for k in m:
        out[f"man_{k}"], out[f"pred_{k}"] = m[k], q[k]
        out[f"err_{k}_pct"] = 100 * (q[k] / m[k] - 1)
    return out
