"""Quick probe: timing + baseline metrics at the two valleys (150 chains)."""
import pathlib
import sys
import time
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import optim_common as oc
import blg_ribbon_model as blg

t0 = time.time()
params = dict(blg.PARAMS)
params["lam_sv"] = 0.5e-3
params["lam_R"] = 0.1e-3
model, lat = oc.build(
    150, params=params, mass_profile=blg.single_kink(0.1, 0.5, y0=7.4),
    edge_potential=0.4, edge_width=1.0)
ys = model.system.y
y0 = 0.5 * (ys.min() + ys.max())
print("y range", ys.min(), ys.max(), "y0", y0, "sites", model.system.num_sites)
t1 = time.time()
model2, lat2 = oc.build(
    150, params=params, mass_profile=blg.single_kink(0.1, 0.5, y0=y0),
    edge_potential=0.4, edge_width=1.0)
recs = oc.analyze(model2, lat2, [oc.K_POINT, oc.K_PRIME], device="cuda:0",
                  batch=8, e_max=0.15, y0=y0)
t2 = time.time()
m = oc.metrics(recs, recs)
print("metrics", m)
print("build %.2fs analyze(2k) %.2fs" % (t1 - t0, t2 - t1))
for r in recs:
    sel = np.abs(r["E"]) <= 0.15
    order = np.argsort(r["E"])
    print("k", r["k"], "n", sel.sum())
    for i in order[:12]:
        print("  E=%.5f S=%+.3f Pk=%.3f Pe=%.3f" % (
            r["E"][i], r["S"][i], r["Pkink"][i], r["Pedge"][i]))
