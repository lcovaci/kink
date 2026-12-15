"""Supplementary: disorder applied independently to each spin-orbital
(magnetic disorder, breaks time-reversal symmetry).  Non-magnetic
Anderson disorder is the main result in run_scaling_field.py."""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import optim_common as oc
import run_scaling_field as rs

rows = []
for sigma in (5.0, 10.0, 20.0):
    for r in range(rs.N_REAL):
        seed = rs.BASE_SEED + 1000 * int(sigma) + r
        m = rs.evaluate(150, sigma=sigma, seed=seed, spin_independent=False)
        rows.append(dict(section="disorder_magnetic", n_chains=150,
                         sigma_meV=sigma, realization=r, seed=seed, **m))
        print(f"[mag] sigma={sigma:.0f} r={r}: score={m['score']:.3f} "
              f"ds_K={m['ds_K']:.3f} ds_Kp={m['ds_Kp']:.3f} "
              f"valley={m['valley']:.3f} Pk={m['Pkink_K']:.3f}")

summary = []
for sigma in (5.0, 10.0, 20.0):
    sel = [x for x in rows if x["sigma_meV"] == sigma]
    s = dict(section="disorder_magnetic_summary", sigma_meV=sigma,
             n_real=len(sel))
    for key in rs.METRIC_KEYS:
        v = np.array([x[key] for x in sel], dtype=float)
        s[key + "_mean"] = float(np.nanmean(v))
        s[key + "_std"] = float(np.nanstd(v))
    summary.append(s)
oc.save_rows(rows, HERE / "disorder_magnetic_rows.json")
oc.save_rows(summary, HERE / "disorder_magnetic_summary.json")
