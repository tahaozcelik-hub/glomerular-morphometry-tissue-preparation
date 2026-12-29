"""Download the HuBMAP kidney masks (all 30 WSIs) and the ten held-out test images of Jain et al. 2023."""
import concurrent.futures as cf
import os
import shutil

from remotezip import open_zip
from sections import WORK_DIR

URL = "https://zenodo.org/api/records/7729610/files/data.zip/content"
OUT = WORK_DIR + "/zenodo"


def one(n):
    z = open_zip(URL)
    i, p = z.getinfo(n), os.path.join(OUT, os.path.basename(n))
    if os.path.exists(p) and os.path.getsize(p) == i.file_size:
        return n, "ok"
    with z.open(n) as s, open(p + ".part", "wb") as d:
        shutil.copyfileobj(s, d, 1 << 22)          # zipfile checks the CRC at the end
    os.replace(p + ".part", p)
    return n, i.file_size


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    N = open_zip(URL).namelist()
    z = open_zip(URL)
    for n in N:
        if n.startswith("data/hubmap/kidney/gt_masks/") and n.endswith(".json"):
            open(os.path.join(OUT, os.path.basename(n)), "wb").write(z.read(n))
    print("masks done", flush=True)
    with cf.ThreadPoolExecutor(4) as ex:
        for r in ex.map(one, [n for n in N if n.startswith("data/hubmap/kidney/images/test/") and n.endswith(".tiff")]):
            print(*r, flush=True)
