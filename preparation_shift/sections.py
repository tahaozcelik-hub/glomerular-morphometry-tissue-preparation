"""All 30 annotated kidney WSIs (Jain et al. 2023, Zenodo 7729609) with donor, preparation and pixel size."""
import json
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path += [REPO, REPO + "/seg", REPO + "/fm"]
from config import CACHE, KAGGLE_DIR, META, MODELS, PRED, RES, WORK_DIR  # noqa: E402,F401

ZEN = WORK_DIR + "/zenodo"      # images and outlines of the 30 annotated sections (get_zenodo.py)

# image, donor, preparation, µm/pixel, HuBMAP registered file; preparation is written in the OME image name
NEW = [
    ("9e81e2693", 67548, "frozen", .65, "VAN0006-LK-4-33?"), ("1eb18739d", 67112, "frozen", .65, "VAN0010-LK-152-162?"),
    ("5d8b53a68", "VAN0029", "frozen", .65, "VAN0029-RK-2-80"), ("5274ef79a", "VAN0031", "frozen", .65, "VAN0031-LK-2-58"),
    ("bacb03928", "VAN0034", "frozen", .65, "VAN0034-RK-4-7"), ("00a67c839", "VAN0032", "FFPE", .5, "VAN0032-RK-5-6"),
    ("0749c6ccc", "VAN0032", "FFPE", .5, "VAN0032-RK-4-5"), ("a14e495cf", "VAN0034", "FFPE", .5, "VAN0034"),
    ("e464d2f6c", "VAN0034", "FFPE", .5, "VAN0034"), ("ff339c0b2", "VAN0034", "FFPE", .5, "VAN0034"),
]


def polys(img_id):
    out = []
    for f in json.load(open(f"{ZEN}/{img_id}.json")):
        g = f["geometry"]
        out += [np.asarray(r[0], float) for r in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"])]
    return out


def area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def table():
    m = pd.read_csv(KAGGLE_DIR + "/HuBMAP-20-dataset_information.csv")
    m["id"] = m.image_file.str[:-5]
    x = pd.read_csv(CACHE + "/index.csv").merge(m[["id", "patient_number"]], on="id")
    old = pd.DataFrame(dict(id=x.id, donor=x.patient_number.astype(str), prep=np.where(x.px_um == .65, "FFPE", "frozen"),
                            px_um=x.px_um, set="discovery", file=""))
    new = pd.DataFrame(NEW, columns=["id", "donor", "prep", "px_um", "file"]).assign(set="new")
    new["donor"] = new.donor.astype(str)
    return pd.concat([old, new], ignore_index=True)


def cache(img_id, kind):
    """Path of a cached array (img, mask, tissue)."""
    return f"{CACHE}/{img_id}_{kind}.npy"


def regions(img_id):
    """Cortex rings in native pixels (class names differ in case between the two releases)."""
    out = []
    for f in json.load(open(f"{ZEN}/{img_id}-anatomical-structure.json")):
        if f["properties"]["classification"]["name"].lower() != "cortex":
            continue
        g = f["geometry"]
        out += [np.asarray(r[0], float) for r in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"])]
    return out


def tissue(img_id):
    """Tissue mask without the unreadable dark scan border (mean brightest channel over 176 µm < 80)."""
    import cv2
    t = np.load(cache(img_id, "tissue"))
    m = np.array(np.load(cache(img_id, "img"), mmap_mode="r")[8::16, 8::16]).max(2).astype(np.float32)
    h, w = min(m.shape[0], t.shape[0]), min(m.shape[1], t.shape[1])
    t = t.copy()
    t[:h, :w] &= cv2.blur(m[:h, :w], (11, 11)) >= 80
    return t


def cortex_mm2(img_id, px):
    import cv2
    t = tissue(img_id)
    m = np.zeros(t.shape, np.uint8)
    for r in regions(img_id):
        cv2.fillPoly(m, [np.round(r * px / 16 * 8).astype(np.int32)], 1, shift=3)
    return (m.astype(bool) & t).sum() * 256 / 1e6
