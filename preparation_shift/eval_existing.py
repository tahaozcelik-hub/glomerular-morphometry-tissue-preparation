"""Existing FFPE-only, frozen-only and mixed models on every annotated section, never on a training donor."""
import json
import os
import time

import pandas as pd

import net
from measure import compare
from sections import PRED, RES, cache, table

from common import FOLD_DONORS

d2f = {str(d): f for f, ds in FOLD_DONORS.items() for d in ds}
out = RES + "/existing_models.csv"
rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
done = {(r["id"], r["model"]) for r in rows}
for name, suf in (("FFPE-only", "_FFPE"), ("frozen-only", "_fresh_frozen"), ("mixed", "")):
    models = [net.load_model(f"fold{k}{suf}") for k in range(4)]
    for r in table().itertuples():
        if (r.id, name) in done or not os.path.exists(cache(r.id, "mask")):
            continue
        t = time.time()
        use = [models[d2f[r.donor]]] if r.donor in d2f else models      # four models only for donors none of them saw
        P = net.infer(use, r.id, r.px_um)
        os.makedirs(f"{PRED}/{name}", exist_ok=True)
        json.dump([p.round(1).tolist() for p in P], open(f"{PRED}/{name}/{r.id}.json", "w"))
        rows.append(dict(id=r.id, donor=r.donor, prep=r.prep, px_um=r.px_um, set=r.set, model=name, n_models=len(use),
                         **compare(r.id, r.px_um, P)))
        x = rows[-1]
        print(name, r.id, r.donor, r.prep, f"R {x['recall']:.3f} P {x['precision']:.3f} n {x['err_n_pct']:+.1f} "
              f"A {x['err_area_pct']:+.1f} MGV {x['err_mgv_pct']:+.1f} | {time.time() - t:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
