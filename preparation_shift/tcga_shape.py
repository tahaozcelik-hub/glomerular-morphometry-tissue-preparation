"""Post hoc: outlines cut by a straight image-block edge or incomplete (low solidity), and the primary effect without them."""
import glob
import json

import cv2
import numpy as np

from sections import PRED, area
from tcga_analysis import line
from tcga_rule import FAR, MIN_A, MIN_N


def shape(p):
    p = np.array(p, np.float32)
    d = np.diff(np.r_[p, p[:1]], axis=0)
    # longest straight horizontal or vertical run
    best = 0
    for ax in (0, 1):
        run = 0
        for v, w in zip(np.abs(d[:, ax]), np.abs(d[:, 1 - ax])):
            run = run + w if v < .05 and w > 0 else 0
            best = max(best, run)
    return best / area(p) ** .5, area(p) / cv2.contourArea(cv2.convexHull(p))


R = []
for f in sorted(glob.glob(PRED + "/tcga_scan/*.json")):
    r = json.load(open(f))
    if r["status"] != "measured":
        continue
    o = np.array(r["ffpe_measured"], float).reshape(-1, 2)
    P = [p for p in r["ffpe"] if area(np.array(p)) >= MIN_A]
    k = (o[:, 1] >= FAR) | np.isnan(o[:, 1])
    if k.sum() < MIN_N:
        continue
    q = lambda a, p: np.c_[a, [shape(x) for x in p]]  # noqa: E731
    R.append((q(o[k, 0], [p for p, z in zip(P, k) if z]), q(np.array(r["frozen_measured"]), [p for p in r["frozen_polys"] if area(np.array(p)) >= MIN_A])))
F, Z = np.vstack([a for a, _ in R]), np.vstack([b for _, b in R])
for n, x in (("FFPE", F), ("frozen", Z)):
    print(n, len(x), f"straight cut {np.mean(x[:, 1] > .5):.3f}  solidity < 0.9: {np.mean(x[:, 2] < .9):.3f}  < 0.95: {np.mean(x[:, 2] < .95):.3f}")
for name, g in (("all", lambda x: x), ("no straight cut", lambda x: x[x[:, 1] <= .5]),
                ("solidity >= 0.90, no cut", lambda x: x[(x[:, 2] >= .9) & (x[:, 1] <= .5)]),
                ("solidity >= 0.95, no cut", lambda x: x[(x[:, 2] >= .95) & (x[:, 1] <= .5)])):
    v = [np.log(g(a)[:, 0].mean() / g(b)[:, 0].mean()) for a, b in R if min(len(g(a)), len(g(b))) >= MIN_N]
    print(line(name, v))
