"""One-to-one matching of outlines on IoU; same rule as validate.match with a faster rasteriser."""
import cv2
import numpy as np

from sections import area


def iou(p, q):
    o = np.floor(np.minimum(p.min(0), q.min(0)))
    w, h = (np.ceil(np.maximum(p.max(0), q.max(0))) - o + 2).astype(int)
    m = np.zeros((2, h, w), np.uint8)
    for k, r in enumerate((p, q)):
        cv2.fillPoly(m[k], [np.round((r - o) * 16).astype(np.int32)], 1, shift=4)
    return (m[0] & m[1]).sum() / max((m[0] | m[1]).sum(), 1)


def match(man, pred, thr=0.5):
    if not len(man) or not len(pred):
        return []
    bm, bp = (np.array([[*p.min(0), *p.max(0)] for p in s]) for s in (man, pred))
    am, ap = (np.array([area(p) for p in s]) for s in (man, pred))
    cand = []
    for i in range(len(man)):
        # IoU cannot exceed the area ratio, so very unequal pairs need no rasterising
        near = (bp[:, 0] < bm[i, 2]) & (bp[:, 2] > bm[i, 0]) & (bp[:, 1] < bm[i, 3]) & (bp[:, 3] > bm[i, 1])
        near &= np.minimum(am[i], ap) / np.maximum(am[i], ap) >= .8 * thr
        cand += [(iou(man[i], pred[j]), i, j) for j in np.where(near)[0]]
    pairs, ui, uj = [], set(), set()
    for v, i, j in sorted(cand, reverse=True):
        if v >= thr and i not in ui and j not in uj:
            pairs.append((i, j, v))
            ui.add(i)
            uj.add(j)
    return pairs
