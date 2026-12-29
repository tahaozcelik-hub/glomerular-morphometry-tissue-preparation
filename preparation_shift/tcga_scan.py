"""Full TCGA scan: read, measure and discard. Only outlines, tile embeddings and small check images are stored.

Few CPU threads, one slide on the GPU. Resumable: finished patients are skipped.
To pause, create the file WORK_DIR/PAUSE; delete it and start again to go on.
"""
import json
import os
import time
from queue import Queue
from threading import Thread

os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(2 ** 40)
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "4"
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

cv2.setNumThreads(4)
torch.set_num_threads(4)
import net  # noqa: E402
import tcga_get  # noqa: E402
import tcga_rule as rule  # noqa: E402
from prep_1um import tissue_mask  # noqa: E402
from sections import PRED, WORK_DIR  # noqa: E402
from svs_remote import read_1um  # noqa: E402

from embed import load_model  # noqa: E402

OUT, STOP = PRED + "/tcga_scan", WORK_DIR + "/PAUSE"
os.makedirs(OUT, exist_ok=True)
os.makedirs(WORK_DIR + "/tcga_scan", exist_ok=True)
T = rule.TILE


def fetch(r):
    for k in range(6):
        try:
            return read_1um(r.file_id)
        except Exception as e:
            err = repr(e)[:150]
            time.sleep(min(20 * 2 ** k, 600))
    return None, dict(error=err)


def tiles(img, tis):
    h, w = img.shape[0] // T, img.shape[1] // T
    q = tis[:h * 14, :w * 14].astype(np.float32).reshape(h, 14, w, 14).mean((1, 3)) >= .6
    yx, E = np.argwhere(q), []
    for b in range(0, len(yx), 128):
        x = torch.from_numpy(np.stack([img[y * T:y * T + T, x * T:x * T + T] for y, x in yx[b:b + 128]]))
        x = x.cuda().permute(0, 3, 1, 2).contiguous().float() / 255
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            E.append(fwd((x - mean) / std).float().cpu().numpy())
    return yx, np.concatenate(E) if E else np.zeros((0, 768))


def check_image(name, img, P):
    """Twelve random outlines and a small overview, for the later visual check."""
    p6 = [p for p in P if rule.area(p) >= rule.MIN_A]
    pad, C = cv2.copyMakeBorder(img, 200, 200, 200, 200, cv2.BORDER_CONSTANT, value=(255,) * 3) if p6 else None, []
    for k in np.random.default_rng(0).permutation(len(p6))[:12]:
        q = p6[k] + 200
        x, y = ((q.min(0) + q.max(0)) / 2).astype(int)
        c = pad[y - 150:y + 150, x - 150:x + 150].copy()
        cv2.polylines(c, [(q - [x - 150, y - 150]).astype(np.int32)], True, (0, 200, 0), 2)
        C.append(cv2.resize(c, (150, 150), interpolation=cv2.INTER_AREA))
    if C:
        cv2.imwrite(f"{WORK_DIR}/tcga_scan/{name}_crops.jpg", np.hstack(C)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])
    cv2.imwrite(f"{WORK_DIR}/tcga_scan/{name}.jpg", cv2.resize(img, None, fx=1 / 16, fy=1 / 16, interpolation=cv2.INTER_AREA)[..., ::-1])


def measure(img):
    tis = tissue_mask(img)
    return tis, net.infer(M, None, 1.0, img=img, tis=tis)


def patient(p, g, got):
    res = dict(patient=p, project=g["FFPE"].project)
    img, q = got
    res["FFPE"] = q
    if img is None or "level_um" not in q:
        return dict(res, status="FFPE slide not readable or without pixel size")
    tis, P = measure(img)
    yx, E = tiles(img, tis)
    if not len(yx):
        return dict(res, status="no tissue")
    t, D = rule.tumour_mm(model, E, yx)
    o = rule.outlines(P, D)
    np.savez_compressed(f"{WORK_DIR}/tcga_scan/{p}_FFPE.npz", emb=E.astype(np.float16), yx=yx, tumour=t)
    check_image(p + "_FFPE", img, P)
    res.update(ffpe=[p_.round(1).tolist() for p_ in P], ffpe_measured=o.tolist(), tumour_share=float(t.sum() / len(yx)))
    if (o[:, 1] != 0).sum() < rule.MIN_N:
        return dict(res, status="too few FFPE glomeruli outside tumour")
    del img
    img, res["frozen"] = fetch(g["frozen"])
    if img is None or "level_um" not in res["frozen"]:
        return dict(res, status="frozen slide not readable or without pixel size")
    _, P = measure(img)
    check_image(p + "_frozen", img, P)
    f = rule.outlines(P)
    return dict(res, frozen_polys=[p_.round(1).tolist() for p_ in P], frozen_measured=f[:, 0].tolist(),
                status="measured" if len(f) >= rule.MIN_N else "too few frozen glomeruli")


if __name__ == "__main__":
    d = tcga_get.choose(10 ** 6)
    order = list(dict.fromkeys(d.patient))[40:]          # the first 40 are the pilot
    todo = [p for p in order if not os.path.exists(f"{OUT}/{p}.json")]
    G = {p: {r.prep: r for r in g.itertuples()} for p, g in d[d.patient.isin(todo)].groupby("patient")}
    X, Y, _ = rule.training()
    model = rule.fit(X, Y)
    M = [net.load_model(f"fold{k}") for k in range(4)]
    m, fwd, (mean, std) = load_model("phikon")
    m.eval().cuda()
    mean, std = (torch.tensor(v).view(1, 3, 1, 1).cuda() for v in (mean, std))
    q = Queue(1)

    def reader():
        for p in todo:
            if os.path.exists(STOP):
                break
            q.put((p, fetch(G[p]["FFPE"])))
        q.put(None)
    Thread(target=reader, daemon=True).start()
    t0, n = time.time(), 0
    while (x := q.get()) is not None and not os.path.exists(STOP):
        r = patient(x[0], G[x[0]], x[1])
        if "error" in {**r.get("FFPE", {}), **r.get("frozen", {})}:       # network trouble: leave for the next start
            print(x[0], "network error, left for later", flush=True)
            continue
        with open(f"{OUT}/{x[0]}.tmp", "w") as h:
            json.dump(r, h)
        os.replace(f"{OUT}/{x[0]}.tmp", f"{OUT}/{x[0]}.json")
        n += 1
        print(f"{time.strftime('%d %H:%M')} {len(order) - len(todo) + n}/{len(order)} {x[0]} {r['status']} | {(time.time() - t0) / n:.0f} s per patient", flush=True)
    print("paused" if os.path.exists(STOP) else "scan finished", flush=True)
