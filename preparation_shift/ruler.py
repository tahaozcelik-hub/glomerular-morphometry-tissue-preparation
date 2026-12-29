"""Pixel-size check: periglomerular nuclear size of every annotated section on the 1 µm/px cache."""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from sections import RES, cache, polys, table


def one(a):
    from nuclear_ruler import nuclei
    i, px = a
    if not os.path.exists(cache(i, "img")):
        return dict(id=i)
    img, P, rng, nuc = np.load(cache(i, "img"), mmap_mode="r"), polys(i), np.random.default_rng(0), []
    used = 0
    for k in rng.permutation(len(P)):
        if used == 60:
            break
        p = P[k] * px
        c, t = (p.min(0) + p.max(0)) / 2, rng.uniform(0, 2 * np.pi)
        x, y = (c + (np.hypot(*(p - c).T).max() + 112) * np.array([np.cos(t), np.sin(t)])).astype(int)
        q = np.asarray(img[max(y - 75, 0):y + 75, max(x - 75, 0):x + 75])
        if q.shape[:2] != (150, 150) or (q.mean(-1) > 220).mean() > .3 or (q.mean(-1) < 15).mean() > .05:
            continue
        nuc += nuclei(q, 1.0)
        used += 1
    a = np.array(nuc)
    return dict(id=i, windows=used, n=len(a), nuc_area=np.median(a[:, 0]), nuc_minor=np.median(a[:, 1]))


if __name__ == "__main__":
    t = table()
    with ProcessPoolExecutor(8) as ex:
        r = pd.DataFrame(ex.map(one, zip(t.id, t.px_um)))
    r = t.merge(r, on="id")
    r.to_csv(RES + "/nuclear_ruler30.csv", index=False)
    print(r.sort_values(["prep", "px_um", "donor"]).drop(columns="set").round(2).to_string())
