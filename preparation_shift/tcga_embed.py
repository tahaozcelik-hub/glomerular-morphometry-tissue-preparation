"""Phikon embeddings of 224-µm tissue tiles of the TCGA pilot slides, with distance to the nearest glomerulus."""
import glob
import json
import os

os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(2 ** 40)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from sections import PRED, WORK_DIR  # noqa: E402
from embed import load_model  # noqa: E402
import net  # noqa: E402,F401  (cudnn settings)
from prep_1um import tissue_mask  # noqa: E402

T = 224
m, fwd, (mean, std) = load_model("phikon")
m.eval().cuda()
mean, std = (torch.tensor(v).view(1, 3, 1, 1).cuda() for v in (mean, std))
os.makedirs(WORK_DIR + "/tcga_emb", exist_ok=True)
for f in sorted(glob.glob(PRED + "/tcga_mixed/*.json")):
    k = os.path.basename(f)[:-5]
    out = f"{WORK_DIR}/tcga_emb/{k}.npz"
    if os.path.exists(out):
        continue
    img = cv2.imread(f"{WORK_DIR}/tcga/{k}.jpg")[..., ::-1]
    tis = tissue_mask(img).astype(np.float32)
    h, w = img.shape[0] // T, img.shape[1] // T
    q = tis[:h * 14, :w * 14].reshape(h, 14, w, 14).mean((1, 3)) >= .6        # tissue grid is 16 µm: 14 cells per tile
    yx = np.argwhere(q)
    E = []
    for b in range(0, len(yx), 128):
        x = np.stack([img[y * T:y * T + T, x * T:x * T + T] for y, x in yx[b:b + 128]])
        x = torch.from_numpy(x).cuda().permute(0, 3, 1, 2).contiguous().float() / 255
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            E.append(fwd((x - mean) / std).float().cpu().numpy())
    P = [np.array(p) for p in json.load(open(f))["polys"]]
    c = np.array([(p.min(0) + p.max(0)) / 2 for p in P]).reshape(-1, 2)
    t = yx[:, ::-1] * T + T / 2
    d = np.sqrt(((t[:, None] - c[None]) ** 2).sum(-1)).min(1) if len(c) and len(t) else np.full(len(t), np.inf)
    np.savez(out, emb=np.concatenate(E).astype(np.float16) if E else np.zeros((0, 768)), yx=yx, dist=d, glom=c, shape=img.shape[:2])
    print(k, len(yx), "tiles", len(P), "glomeruli", flush=True)
