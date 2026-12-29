"""H&E accuracy: PAS-trained models on 53 annotated human H&E regions (Zenodo 4299694), no retraining.

The archive gives no usable pixel size. Nuclei indicate 0.4-0.6 µm (he_scale.py), i.e. a 20x scan: 0.5 µm is the
primary value for all slides, 0.4 and 0.6 µm are the sensitivity analysis.

usage: python he_eval.py <mixed|strong> [model names ...]   (ensemble)
"""
import glob
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

import net
from matching import match
from sections import RES, WORK_DIR, area

name = sys.argv[1]
M = [net.load_model(f"fold{k}") for k in range(4)] if name == "mixed" else \
    [net.load_model(p) for p in sys.argv[2:]]
PX = (.5, .4, .6)


def load(f):
    c = f.replace("_mask.png", ".npz")          # reduced images are kept: the originals are slow to decode
    if not os.path.exists(c):
        im = cv2.imread(f.replace("_mask", ""))[..., ::-1]
        np.savez(c, *[cv2.resize(im, None, fx=p, fy=p, interpolation=cv2.INTER_AREA) for p in PX])
    z = np.load(c)
    return f, [z[f"arr_{k}"] for k in range(len(PX))], cv2.imread(f, cv2.IMREAD_UNCHANGED)


def ahead(F, n=4):
    with ThreadPoolExecutor(n) as ex:
        q = [ex.submit(load, f) for f in F[:n]]
        for k in range(len(F)):
            yield q.pop(0).result()
            if k + n < len(F):
                q.append(ex.submit(load, F[k + n]))


rows = []
for f, imgs, m in ahead(sorted(glob.glob(WORK_DIR + "/he_roi/*_mask.png"))):
    ip = f.replace("_mask", "")
    # mask colours of the archive: green = normal, red = sclerosed (BGR order here)
    red = (m[..., 2] > 127) & (m[..., 1] < 128) if m.ndim == 3 else np.zeros(m.shape, bool)
    m = m if m.ndim == 2 else m[..., :3].max(-1)
    cs, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    man0 = [np.vstack([c[:, 0], c[:1, 0]]).astype(float) for c in cs if cv2.contourArea(c) >= 2500]
    scl = []
    for p in man0:
        x, y, w, h = cv2.boundingRect(p.astype(np.int32))
        b = np.zeros((h, w), np.uint8)
        cv2.fillPoly(b, [p.astype(np.int32) - [x, y]], 1)
        scl.append(red[y:y + h, x:x + w][b > 0].mean() > .5)
    scl = np.array(scl, bool)
    for px, img in zip(PX, imgs):
        P = net.infer(M, None, 1.0, img=img, tis=np.ones([s // 16 + 1 for s in img.shape[:2]], bool))
        man = [p * px for p in man0]
        pr = match(man, P)
        rows.append(dict(px=px, roi=os.path.basename(ip)[:-4], n_man=len(man), n_pred=len(P), tp=len(pr), n_scl=int(scl.sum()),
                         tp_scl=int(sum(scl[i] for i, _, _ in pr)),
                         a_man=sum(area(man[i]) for i, _, _ in pr), a_pred=sum(area(P[j]) for _, j, _ in pr)))
    print(rows[-3], flush=True)
d = pd.DataFrame(rows)
d["centre"], d["slide"] = d.roi.str[:6], d.roi.str[:10]
d.to_csv(f"{RES}/he_{name}.csv", index=False)


def summary(c):
    g = d.groupby(c)[["n_man", "n_pred", "tp", "a_man", "a_pred"]].sum()
    return g.assign(recall=g.tp / g.n_man, precision=g.tp / g.n_pred, count_err=100 * (g.n_pred / g.n_man - 1),
                    area_err_matched=100 * (g.a_pred / g.a_man - 1)).drop(columns=["a_man", "a_pred"]).round(2)


e = d[d.px == .5].groupby("centre")[["n_man", "tp", "n_scl", "tp_scl"]].sum()
e.loc["all"] = e.sum()
print(e.assign(recall_sclerosed=e.tp_scl / e.n_scl, recall_normal=(e.tp - e.tp_scl) / (e.n_man - e.n_scl)).round(2))
print(summary(["px"]), summary(["px", "centre"]), summary(["px", "slide"]).loc[.5], sep="\n")
