"""Adapt FFPE-only models to frozen sections with 0-4 annotated frozen donors; donor-held-out tests.

Adaptation uses one discovery frozen section (0.50 µm/px style) per added donor plus FFPE replay. Tests: every section
of the held-out fold, and the sections of donors VAN0029/31/32/34, which no model has seen.
usage: python fewshot.py <shard> <n_shards> [variant ...]     variants: base, adabn, reinhard, strong, ft, ft_noreplay, strong_ft
"""
import copy
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

import net
from measure import compare
from sections import KAGGLE_DIR, MODELS, PRED, RES, cache, table, tissue

FOLDS = {0: ["66999", "67177", "68138"], 1: ["67347", "68304", "65631"],
         2: ["67548", "68250", "67112"], 3: ["67026", "63921", "68555"]}
POOL = {"63921": "1e2425f28", "66999": "4ef6695ce", "67026": "e79de561c", "67112": "c68fe75ea", "67347": "afa5e8098",
        "67548": "54f2eec69", "68138": "d488c759a", "68250": "095bf7a1f", "68304": "26dc41664", "68555": "57512b7f1"}
STEPS, LR = 300, 1e-4
T = table()
T = T[[os.path.exists(cache(i, "mask")) for i in T.id]]


def tests(k):
    # donors no model has seen; one FFPE section per donor is enough to monitor retention
    ext = T.donor.str.startswith("VAN") & ~T.id.isin(["0749c6ccc", "e464d2f6c", "ff339c0b2"])
    return T[T.donor.isin(FOLDS[k]) | ext]


def ffpe_train(k):      # the sections the FFPE-only model of this fold was trained on
    return T[(T.prep == "FFPE") & (T.set == "discovery") & ~T.donor.isin(FOLDS[k])
             & [os.path.exists(f"{KAGGLE_DIR}/train/{i}.json") for i in T.id]].id.tolist()


def base_model(k, strong=False):
    if not strong:
        return net.load_model(f"fold{k}_FFPE")
    p = f"{MODELS}/strong_fold{k}.pt"
    if not os.path.exists(p):
        ids = ffpe_train(k)
        torch.manual_seed(100 + k)
        m = net.train(net.make_model(), net.load_patches(ids), ids, 1800, 3e-4, 100 + k, strong=True, warm=200)
        torch.save(m.state_dict(), p)
    return net.load_model(f"strong_fold{k}")


@torch.no_grad()
def adabn(m, img_id):
    """Replace the batch-norm statistics by those of unlabelled tissue tiles of the section itself."""
    m = copy.deepcopy(m)
    for b in m.modules():
        if isinstance(b, torch.nn.BatchNorm2d):
            b.reset_running_stats()
            b.momentum = None
    m.train()
    img, tis = np.load(cache(img_id, "img"), mmap_mode="r"), np.argwhere(tissue(img_id)) * 16
    rng = np.random.default_rng(0)
    for _ in range(20):
        yx = tis[rng.integers(len(tis), size=16)]
        x = np.stack([img[y:y + 512, x:x + 512] for y, x in
                      (np.clip(c - 256, 0, np.array(img.shape[:2]) - 512) for c in yx)])
        with torch.autocast("cuda", dtype=torch.float16):
            m(net.norm(torch.from_numpy(x).cuda()))
    return m.eval()


def od_stats(img_ids):
    v = []
    for i in img_ids:
        img, tis = np.load(cache(i, "img"), mmap_mode="r"), np.argwhere(tissue(i)) * 16 + 8
        s = tis[np.random.default_rng(0).integers(len(tis), size=4000)]
        s = np.sort(s.view("i8,i8"), axis=0).view("i8").reshape(-1, 2)
        s = s[(s[:, 0] < img.shape[0]) & (s[:, 1] < img.shape[1])]
        q = np.array([img[y, x] for y, x in s], np.float32)
        v.append(-np.log((q + 1) / 256))
    v = np.concatenate(v)
    return torch.tensor(v.mean(0)).cuda(), torch.tensor(v.std(0)).cuda()


def reinhard(k):
    """Match mean and SD of the optical density of the section to the FFPE training sections."""
    m0, s0 = od_stats(ffpe_train(k))

    def make(img_id):
        m1, s1 = od_stats([img_id])
        return lambda x: (torch.exp(-((-torch.log((x.float() + 1) / 256) - m1) / s1 * s0 + m0)) * 256 - 1).clamp(0, 255)
    return make


def subsets(k):         # three nested donor orders per fold
    pool = [d for d in POOL if d not in FOLDS[k]]
    return [list(np.random.default_rng(10 * k + s).permutation(pool)[:4]) for s in range(3)]


def main(shard, n, *variants):
    out = f"{RES}/fewshot_{shard}.csv"
    rows = pd.read_csv(out, dtype={"donor": str}).to_dict("records") if os.path.exists(out) else []
    done = {(r["variant"], r["fold"], r["subset"], r["k"], r["id"]) for r in rows}
    jobs = []
    for v in variants:
        for f in range(4):
            if v in ("ft", "ft_noreplay", "strong_ft"):
                jobs += [(v, f, s, k) for k in ((1, 2, 3, 4) if v == "ft" else (1, 4))
                         for s in range(1 if v == "ft_noreplay" else 3)]
            else:
                jobs.append((v, f, 0, 0))
    jobs.sort(key=lambda j: j[2])        # complete one donor order for every fold first
    pool = ProcessPoolExecutor(3)       # matching runs on the CPU while the GPU goes on
    for v, f, s, k in jobs[int(shard)::int(n)]:
        te = [r for r in tests(f).itertuples() if (v, f, s, k, r.id) not in done]
        if not te:
            continue
        m, add = base_model(f, strong=v.startswith("strong")), []
        if k:
            add = subsets(f)[s][:k]
            fz, ff = [POOL[d] for d in add], ffpe_train(f) if v != "ft_noreplay" else []
            w = [1 / len(fz)] * len(fz) + [1 / len(ff)] * len(ff) if ff else [1 / len(fz)] * len(fz)
            m = net.train(m, net.load_patches(fz + ff), fz + ff, STEPS, LR, 1000 * f + 10 * s + k, w, strong=v == "strong_ft")
            torch.save(m.state_dict(), f"{MODELS}/{v}_fold{f}_s{s}_k{k}.pt")
        rein = reinhard(f) if v == "reinhard" else None
        res = []
        for r in te:
            P = net.infer(adabn(m, r.id) if v == "adabn" else m, r.id, r.px_um, rein(r.id) if rein else None)
            os.makedirs(f"{PRED}/fs", exist_ok=True)
            json.dump([p.round(1).tolist() for p in P], open(f"{PRED}/fs/{v}_f{f}_s{s}_k{k}_{r.id}.json", "w"))
            res.append((r, pool.submit(compare, r.id, r.px_um, P)))
        rows += [dict(variant=v, fold=f, subset=s, k=k, added="|".join(add), id=r.id, donor=r.donor, prep=r.prep, px_um=r.px_um,
                      set=r.set, **c.result()) for r, c in res]
        pd.DataFrame(rows).to_csv(out, index=False)
        q = pd.DataFrame(rows[-len(te):])
        print(v, f, s, k, "|".join(add), q.groupby(["prep", "set"])[["recall", "precision", "err_n_pct", "err_area_pct"]].mean().round(2)
              .reset_index().to_dict("records"), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
