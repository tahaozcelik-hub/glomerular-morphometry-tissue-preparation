"""Glomeruli in the TCGA pilot slides (H&E, 1 µm/px JPEG); a slide counts when at least 10 glomeruli are found."""
import glob
import json
import os
import sys

os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(2 ** 40)
import cv2  # noqa: E402

import net  # noqa: E402
from sections import PRED, WORK_DIR  # noqa: E402
from prep_1um import tissue_mask  # noqa: E402

name = sys.argv[1]
M = [net.load_model(f"fold{k}") for k in range(4)] if name == "mixed" else [net.load_model(p) for p in sys.argv[2:]]
os.makedirs(f"{PRED}/tcga_{name}", exist_ok=True)
for f in sorted(glob.glob(WORK_DIR + "/tcga/*.jpg")):
    out = f"{PRED}/tcga_{name}/{os.path.basename(f)[:-4]}.json"
    if os.path.exists(out) or not os.path.exists(f + ".json"):
        continue
    img = cv2.imread(f)[..., ::-1]           # stored at 1.000 µm/px (checked against six original slide headers)
    tis = tissue_mask(img)
    P = net.infer(M, None, 1.0, img=img, tis=tis)
    json.dump(dict(tissue_mm2=float(tis.sum() * 256 / 1e6), polys=[p.round(1).tolist() for p in P]), open(out, "w"))
    print(os.path.basename(f)[:-4], len(P), "tissue", round(tis.sum() * 256 / 1e6), "mm2", flush=True)
