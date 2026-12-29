"""Donor-balanced blinded reading without model output. Writes two HTML forms (A, B; different order) and a separate key.

8 paired donors x 2 preparations x 10 glomeruli = 160 cases + 16 hidden repeats (one per donor and preparation).
Four of the ten per cell are also outlined (capsule and tuft): 64 cases. The two histologists filled in form B together.
"""
import base64
import json
import os

import cv2
import numpy as np
import pandas as pd

from sections import KAGGLE_DIR, WORK_DIR, ZEN, polys, table

from wsi_io import WSI  # noqa: E402

OUT, PX, FIELD = WORK_DIR + "/review", 0.65, 400       # common µm/pixel and field width in µm
N_CELL, N_DRAW = 10, 4

t = table()
t = t[t.groupby("donor").prep.transform("nunique") == 2]
rng = np.random.default_rng(20261226)
rows = []
for (d, p), g in t.groupby(["donor", "prep"]):
    pool = [(r.id, k) for r in g.itertuples() for k in range(len(polys(r.id)))]
    # spread over the sections of the cell as evenly as possible, random within section
    by = {i: list(rng.permutation([k for j, k in pool if j == i])) for i in g.id}
    pick, ids = [], list(rng.permutation(g.id))
    while len(pick) < N_CELL:
        i = ids[len(pick) % len(ids)]
        pick.append((i, int(by[i].pop())))
    draw = set(rng.permutation(N_CELL)[:N_DRAW])
    rep = int(rng.choice([k for k in range(N_CELL) if k not in draw]))
    for n, (i, k) in enumerate(pick):
        rows.append(dict(donor=d, prep=p, img_id=i, glom=k, draw=n in draw, repeat=False))
        if n == rep:
            rows.append(dict(donor=d, prep=p, img_id=i, glom=k, draw=False, repeat=True))
s = pd.DataFrame(rows)
jpg = {}
for i, g in s.groupby("img_id"):
    r = t.set_index("id").loc[i]
    path = next(q for q in (f"{KAGGLE_DIR}/train/{i}.tiff", f"{KAGGLE_DIR}/test/{i}.tiff", f"{ZEN}/{i}.tiff") if os.path.exists(q))
    w, P, side = WSI(path), polys(i), int(round(FIELD / r.px_um))
    for k in g.glom.unique():
        c = (P[k].min(0) + P[k].max(0)) / 2
        q = w.read_region(int(c[1]) - side // 2, int(c[0]) - side // 2, side, side)
        q = cv2.resize(q, (round(FIELD / PX),) * 2, interpolation=cv2.INTER_AREA if r.px_um < PX else cv2.INTER_LINEAR)
        jpg[i, k] = base64.b64encode(cv2.imencode(".jpg", q[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])[1]).decode()
    w.close()
html = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "blind_template.html"), encoding="utf8").read()
for reader, seed in (("A", 1), ("B", 2)):
    o = np.random.default_rng(seed).permutation(len(s))
    s[f"case_{reader}"] = ""
    cases = []
    for n, j in enumerate(o, 1):
        x = s.iloc[j]
        s.loc[s.index[j], f"case_{reader}"] = f"{reader}{n:03d}"
        cases.append(dict(id=f"{reader}{n:03d}", draw=bool(x.draw), img=jpg[x.img_id, x.glom]))
    open(f"{OUT}/form_{reader}.html", "w", encoding="utf8").write(
        html.replace("__READER__", reader).replace("__PX__", str(PX)).replace("__CASES__", json.dumps(cases)))
s.to_csv(OUT + "/key.csv", index=False)
print(s.groupby(["donor", "prep"]).agg(n=("glom", "size"), draw=("draw", "sum"), rep=("repeat", "sum"), sections=("img_id", "nunique")))
