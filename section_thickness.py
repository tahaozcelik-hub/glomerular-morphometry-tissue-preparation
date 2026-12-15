"""Largest bias that section thickness could add to the frozen versus FFPE comparison (overprojection).

A glomerulus is modelled as a sphere of diameter D. In a section of thickness t it is seen at its largest
projection, so the visible centres span D + t: a fraction t / (D + t) of the profiles shows the equator and the
rest a random level of the sphere. Profiles below 2,500 um2 are discarded, as in the segmentation.
Output: results/section_thickness_bias.csv (per cent excess of a 10-um section over a thinner one).
"""
import os

import numpy as np
import pandas as pd

from config import RES

MIN_AREA, T_FROZEN, N = 2500.0, 10.0, 4_000_000


def sample(d_mean, cv, t, rng):
    s = np.sqrt(np.log(1 + cv ** 2))
    d = np.exp(rng.normal(np.log(d_mean) - s ** 2 / 2, s, N)) if cv else np.full(N, d_mean)
    keep = rng.random(N) < (d + t) / (d.max() + t)              # P(hit) is proportional to D + t
    d = d[keep]
    z = np.maximum(rng.random(d.size) * (d + t) - t, 0) / 2     # distance of the visible level from the equator
    a = np.pi * ((d / 2) ** 2 - z ** 2)
    ok = a > MIN_AREA
    return np.median(a[ok]), a[ok].mean(), (d_mean + t) * ok.mean()   # last: profiles per unit area (relative)


def main():
    g = pd.read_csv(os.path.join(RES, "pred_glomerulus_morphometry.csv"))
    g = g[g.region.str.contains("Cortex") & (g.prep == "fresh_frozen")]
    mean_area = g.area_um2.mean()
    d0 = 2 * np.sqrt(1.5 * mean_area / np.pi)                   # mean section of a sphere = 2/3 of its equator
    print(f"frozen mean profile area {mean_area:.0f} um2 -> sphere diameter {d0:.0f} um")
    rng = np.random.default_rng(0)
    rows = []
    for d in (150, 180, round(d0)):
        for cv in (0.0, 0.15):
            f = sample(d, cv, T_FROZEN, rng)
            for t in (2, 3, 4, 5):
                p = sample(d, cv, t, rng)
                rows.append(dict(diameter_um=d, diameter_cv=cv, ffpe_thickness_um=t,
                                 median_area_pct=100 * (f[0] / p[0] - 1), mean_area_pct=100 * (f[1] / p[1] - 1),
                                 mgv_pct=100 * ((f[1] / p[1]) ** 1.5 - 1), density_pct=100 * (f[2] / p[2] - 1)))
    out = pd.DataFrame(rows).round(2)
    out.to_csv(os.path.join(RES, "section_thickness_bias.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
