"""Training on pre-extracted patches with GPU augmentation, and fast section inference."""
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from sections import MODELS, WORK_DIR, cache

from common import make_model
from infer import MARGIN, STEP, TILE, TISSUE_STEP, polygons

DEV = torch.device("cuda")
torch.backends.cudnn.benchmark = True
RGB2HED = torch.linalg.inv(torch.tensor([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]]))


def load_patches(ids):
    return {i: (np.load(f"{WORK_DIR}/patches/{i}_x.npy", mmap_mode="r"),
                np.load(f"{WORK_DIR}/patches/{i}_y.npy", mmap_mode="r")) for i in ids}


def batch(P, ids, rng, n, w=None):
    x, y = np.empty((n, 512, 512, 3), np.uint8), np.empty((n, 512, 512), np.uint8)
    for k in range(n):
        X, Y = P[ids[rng.choice(len(ids), p=w)]]
        j, a, b = rng.integers(len(X)), *rng.integers(0, 65, 2)
        x[k], y[k] = X[j, a:a + 512, b:b + 512], Y[j, a:a + 512, b:b + 512]
    return x, y


def augment(x, y, g, strong=False):
    """Flips/rotation per batch element pair, brightness/contrast/saturation per image; `strong` adds stain jitter."""
    n = len(x)
    if torch.rand(1, generator=g) < .5:
        x, y = x.flip(2), y.flip(2)
    if torch.rand(1, generator=g) < .5:
        x, y = x.flip(1), y.flip(1)
    if torch.rand(1, generator=g) < .5:
        x, y = x.transpose(1, 2), y.transpose(1, 2)
    x = x.float() / 255
    r = lambda s: ((torch.rand(n, 1, 1, 1, generator=g) * 2 - 1) * s).to(x.device)  # noqa: E731
    if strong:      # multiplicative and additive jitter of the stain concentrations, wide gamma and channel gain
        M = RGB2HED.to(x)
        od = -torch.log(x.clamp(1 / 255, 1)) @ M
        a = 1 + torch.cat([r(.5), r(.5), r(.5)], -1)
        b = torch.cat([r(.08), r(.08), r(.08)], -1)
        x = torch.exp(-((od * a + b) @ torch.linalg.inv(M))).clamp(0, 1)
        x = (x * (1 + torch.cat([r(.15), r(.15), r(.15)], -1))).clamp(0, 1) ** torch.exp(r(.4))
    m = x.mean((1, 2), keepdim=True)
    x = (x - m) * (1 + r(.15)) + m * (1 + r(.15))
    gray = x.mean(-1, keepdim=True)
    x = (gray + (x - gray) * (1 + r(.25))).clamp(0, 1)
    return x * 255, y


def dice_loss(o, y):
    p = torch.sigmoid(o)
    return 1 - ((2 * (p * y).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)).mean()


def train(model, P, ids, steps, lr, seed, weights=None, strong=False, bs=16, warm=50):
    model.to(DEV).train()
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * .5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    sc = torch.amp.GradScaler()
    w = None if weights is None else np.asarray(weights) / np.sum(weights)
    with ThreadPoolExecutor(8) as ex:
        fut = [ex.submit(batch, P, ids, np.random.default_rng((seed, s)), bs, w) for s in range(min(24, steps))]
        for s in range(steps):
            x, y = fut.pop(0).result()
            if s + 24 < steps:
                fut.append(ex.submit(batch, P, ids, np.random.default_rng((seed, s + 24)), bs, w))
            x, y = torch.from_numpy(x).to(DEV), torch.from_numpy(y).to(DEV)
            x, y = augment(x, y, g, strong)
            with torch.autocast("cuda", dtype=torch.float16):
                o = model(norm(x))
                loss = F.binary_cross_entropy_with_logits(o, y.float()[:, None]) + dice_loss(o.float(), y.float()[:, None])
            opt.zero_grad(set_to_none=True)
            sc.scale(loss).backward()
            sc.step(opt)
            sc.update()
            sch.step()
    torch.cuda.empty_cache()
    return model.eval()


MEAN = torch.tensor([.485, .456, .406]) * 255
STD = torch.tensor([.229, .224, .225]) * 255


def norm(x):
    return ((x.float() - MEAN.to(x.device)) / STD.to(x.device)).permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def infer(model, img_id, px, transform=None, img=None, tis=None):
    """Polygons in native pixels; same tiling as seg/infer.py, no test-time augmentation."""
    img = np.load(cache(img_id, "img"), mmap_mode="r") if img is None else img
    tis = np.load(cache(img_id, "tissue")) if tis is None else tis
    models = model if isinstance(model, list) else [model]
    H, W = img.shape[:2]
    prob, co = np.zeros((H, W), np.uint8), []
    for y in range(-MARGIN, H - MARGIN, STEP):
        for x in range(-MARGIN, W - MARGIN, STEP):
            a, b = max(y + MARGIN, 0) // TISSUE_STEP, max(x + MARGIN, 0) // TISSUE_STEP
            if tis[a:(y + TILE - MARGIN) // TISSUE_STEP + 1, b:(x + TILE - MARGIN) // TISSUE_STEP + 1].any():
                co.append((y, x))

    def tiles(b):
        T = np.full((len(co[b:b + 8]), TILE, TILE, 3), 255, np.uint8)
        for t, (y, x) in zip(T, co[b:b + 8]):
            ys, xs, ye, xe = max(y, 0), max(x, 0), min(y + TILE, H), min(x + TILE, W)
            t[ys - y:ye - y, xs - x:xe - x] = img[ys:ye, xs:xe]
        return T
    ex = ThreadPoolExecutor(3)
    fut = {b: ex.submit(tiles, b) for b in range(0, min(len(co), 48), 8)}
    for b in range(0, len(co), 8):
        T = fut.pop(b).result()
        if b + 48 < len(co):
            fut[b + 48] = ex.submit(tiles, b + 48)
        x_ = torch.from_numpy(T).to(DEV)
        if transform is not None:
            x_ = transform(x_)
        with torch.autocast("cuda", dtype=torch.float16):
            p = sum(torch.sigmoid(m(norm(x_)).float())[:, 0] for m in models) / len(models)
        p = (p * 255).round().byte().cpu().numpy()
        for (y, x), q in zip(co[b:b + 8], p):
            ys, xs = max(y + MARGIN, 0), max(x + MARGIN, 0)
            ye, xe = min(y + TILE - MARGIN, H), min(x + TILE - MARGIN, W)
            prob[ys:ye, xs:xe] = q[ys - y:ye - y, xs - x:xe - x]
    ex.shutdown()
    return polygons(prob, px)


def load_model(name):
    m = make_model(pretrained=False)
    m.load_state_dict(torch.load(f"{MODELS}/{name}.pt", map_location="cpu", weights_only=True))
    return m.to(DEV).eval()
