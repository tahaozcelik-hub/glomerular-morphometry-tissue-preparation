"""Pre-extract random 576-µm patches (image + mask) of every annotated section, so that training is not disk bound.

60% are centred near a manual glomerulus, the rest anywhere in tissue (same rule as the main pipeline).
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from sections import WORK_DIR, cache, polys, table

SIDE, N = 576, 400
OUT = WORK_DIR + "/patches"


def one(r):
    if os.path.exists(f"{OUT}/{r.id}_x.npy") or not os.path.exists(cache(r.id, "mask")):
        return
    img, mask = (np.load(cache(r.id, k), mmap_mode="r") for k in ("img", "mask"))
    tis = np.argwhere(np.load(cache(r.id, "tissue")))
    cen = np.array([(p.min(0) + p.max(0)) / 2 for p in polys(r.id)])[:, ::-1] * r.px_um
    rng = np.random.default_rng(int(r.id[:6], 16))
    X, Y = np.empty((N, SIDE, SIDE, 3), np.uint8), np.empty((N, SIDE, SIDE), np.uint8)
    for k in range(N):
        if k < 0.6 * N:
            c = cen[rng.integers(len(cen))] + rng.uniform(-200, 200, 2)
        else:
            c = (tis[rng.integers(len(tis))] + rng.random(2)) * 16
        y, x = (int(np.clip(v - SIDE // 2, 0, s - SIDE)) for v, s in zip(c, mask.shape))
        X[k], Y[k] = img[y:y + SIDE, x:x + SIDE], mask[y:y + SIDE, x:x + SIDE]
    np.save(f"{OUT}/{r.id}_x.npy", X)
    np.save(f"{OUT}/{r.id}_y.npy", Y)
    print(r.id, Y.mean().round(3), flush=True)


os.makedirs(OUT, exist_ok=True)
with ThreadPoolExecutor(6) as ex:
    list(ex.map(one, [r for r in table().itertuples() if len(sys.argv) < 2 or r.id in sys.argv[1:]]))
