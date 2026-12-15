"""Quick timing / sanity check for one SOC configuration."""
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import blg_ribbon_model as blg
import optim_common as oc

N_CHAINS = 150
DEVICE = "cuda:1"

t0 = time.time()
params = dict(blg.PARAMS)
params["lam_sv"] = 0.5e-3
params["lam_R"] = 0.1e-3
params["lam_int"] = 0.042e-3

model0, _ = blg.build_model(n_chains=N_CHAINS)
y0 = 0.5 * (model0.system.y.min() + model0.system.y.max())

model, lat = oc.build(
    N_CHAINS, params,
    mass_profile=blg.single_kink(0.1, 0.15, y0=y0),
    edge_potential=0.4, edge_width=1.0,
)
t_build = time.time() - t0
print(f"build: {t_build:.2f} s, sites={model.system.num_sites}")

t1 = time.time()
recs = oc.analyze(model, lat, [oc.K_POINT, oc.K_PRIME], device=DEVICE,
                  batch=8, e_max=0.15, kink_half=3.0, edge_half=2.0, y0=y0)
t_an = time.time() - t1
print(f"analyze (2 k): {t_an:.2f} s")

m = oc.metrics([recs[0]], [recs[1]])
for k, v in m.items():
    print(f"  {k}: {v}")
print(f"total: {time.time() - t0:.2f} s")
