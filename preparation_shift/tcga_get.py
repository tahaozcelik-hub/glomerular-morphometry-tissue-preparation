"""TCGA pilot: 40 random patients (seed 2026) with a frozen non-tumour slide and an FFPE diagnostic slide.

Only the pyramid level needed for 1 µm/px is read (HTTP ranges); the result is stored as JPEG.
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(2 ** 40)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from svs_remote import read_1um  # noqa: E402
from sections import META, RES, WORK_DIR

D = WORK_DIR + "/tcga"


def choose(n=40):
    C = [c for c in json.load(open(META + "/tcga_cases.json")) if c[2]["fz"] and c[2]["dxt"]]
    rows = []
    for k in np.random.default_rng(2026).permutation(len(C))[:n]:
        proj, pat, s = C[k]
        for prep, L in (("frozen", s["fz"]), ("FFPE", s["dxt"])):
            f, name, size = max(L, key=lambda v: v[2])       # one slide per preparation, the largest
            rows.append(dict(project=proj, patient=pat, prep=prep, file_id=f, name=name, size=size))
    return pd.DataFrame(rows)


def one(r):
    out = f"{D}/{r.patient}_{r.prep}.jpg"
    if os.path.exists(out + ".json"):
        return
    for k in range(4):
        try:
            img, q = read_1um(r.file_id)
            if img is not None:
                cv2.imwrite(out, img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
            json.dump(q, open(out + ".json", "w"))
            print(r.patient, r.prep, q, flush=True)
            return
        except Exception as e:
            print("retry", r.patient, r.prep, repr(e)[:150], flush=True)
            time.sleep(10)
    print("FAILED", r.patient, r.prep, flush=True)


if __name__ == "__main__":
    os.makedirs(D, exist_ok=True)
    t = choose()
    t.to_csv(RES + "/tcga_pilot_cases.csv", index=False)
    print(t.project.value_counts().to_dict(), t.groupby("prep")["size"].sum() / 1e9, flush=True)
    if len(sys.argv) < 2:
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(one, t.sort_values("size").itertuples()))
