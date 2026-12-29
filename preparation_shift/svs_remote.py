"""Read only the ~1 µm/px pyramid level of a remote SVS (HTTP ranges), so the full file is never downloaded."""
import math
import re

import cv2
import numpy as np
import tifffile
from remotezip import HttpFile
from concurrent.futures import ThreadPoolExecutor

URL = "https://api.gdc.cancer.gov/data/"
CHUNK = 8 << 20


def read_1um(file_id, conn=2):
    h = HttpFile(URL + file_id, block=1 << 18)
    t = tifffile.TiffFile(h)
    p0 = t.pages[0]
    m = re.search(r"MPP\s*=\s*([\d.]+)", p0.description or "")
    if not m:
        return None, dict(mpp=None)
    mpp = float(m.group(1))
    lv = [p for p in t.pages if p.is_tiled]
    ds = [p0.imagewidth / p.imagewidth for p in lv]
    k = max(i for i, d in enumerate(ds) if d * mpp <= 1.1 or i == 0)
    p, f = lv[k], ds[k] * mpp
    off, cnt = np.array(p.dataoffsets), np.array(p.databytecounts)
    a, b = int(off[cnt > 0].min()), int((off + cnt).max())
    with ThreadPoolExecutor(conn) as ex:
        buf = b"".join(ex.map(lambda s: h.fetch(s, min(CHUNK, b - s)), range(a, b, CHUNK)))
    H, W, th, tw = p.imagelength, p.imagewidth, p.tilelength, p.tilewidth
    nx = math.ceil(W / tw)
    raw = np.full((H, W, 3), 255, np.uint8)

    def put(i):
        if cnt[i]:
            q = p.decode(buf[off[i] - a:off[i] - a + cnt[i]], i, jpegtables=p.jpegtables)[0]
            q = np.asarray(q).reshape(np.asarray(q).shape[-3:])[..., :3]
            y, x = i // nx * th, i % nx * tw
            raw[y:y + th, x:x + tw] = q[:H - y, :W - x]
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(put, range(len(off))))
    img = cv2.resize(raw, (round(W * f), round(H * f)), interpolation=cv2.INTER_AREA) if abs(f - 1) > .005 else raw
    return img, dict(mpp=mpp, level=k, level_um=f, H=img.shape[0], W=img.shape[1], mb=round((b - a) / 1e6), full_mb=round(h.size / 1e6))
