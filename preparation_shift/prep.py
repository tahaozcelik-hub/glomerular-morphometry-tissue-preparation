"""Resample the new Zenodo sections to 1 µm/px and rasterise every manual mask that is not cached yet."""
import os

import cv2
import numpy as np

from sections import CACHE, ZEN, cache, polys, table

from prep_1um import resample, tissue_mask  # noqa: E402
from wsi_io import WSI  # noqa: E402

os.makedirs(CACHE, exist_ok=True)
for r in table().itertuples():
    ip = cache(r.id, "img")
    if not os.path.exists(ip):
        tif = f"{ZEN}/{r.id}.tiff"
        if not os.path.exists(tif):
            print("missing", r.id)
            continue
        w = WSI(tif)
        img = resample(w, r.px_um, ip + ".tmp.npy")
        w.close()
        del img
        os.replace(ip + ".tmp.npy", ip)
        np.save(cache(r.id, "tissue"), tissue_mask(np.load(ip, mmap_mode="r")))
        print("resampled", r.id, flush=True)
    mp = cache(r.id, "mask")
    if not os.path.exists(mp):
        m = np.zeros(np.load(ip, mmap_mode="r").shape[:2], np.uint8)
        for p in polys(r.id):
            cv2.fillPoly(m, [np.round(p * r.px_um * 8).astype(np.int32)], 1, shift=3)
        np.save(mp, m)
        print("mask", r.id, m.mean().round(4), flush=True)
