"""
Random search over SOC parameters for spin/valley filtering of a single
mass kink in a proximitized BLG ribbon.

Fixed:  n_chains=150, edge_potential=0.4 eV, edge_width=1 nm,
        U=20 meV, Delta_d=19 meV, wall centre at the ribbon middle.

Search (random sample of the full 5x5x3x3x3 grid + baseline):
        lambda_sv in {0.25,0.5,1.0,1.5,2.0} meV
        lambda_R  in {0,0.1,0.3,0.5,1.0} meV
        lambda_int in {0.02,0.042,0.08} meV
        Delta0    in {0.05,0.1,0.2} eV
        w         in {0.15,0.5,1.0} nm

Metrics are evaluated at K and K' only (see optim_common).

Outputs (in this directory):
  search_results.json / .csv
"""

import itertools
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import blg_ribbon_model as blg
import optim_common as oc

HERE = pathlib.Path(__file__).resolve().parent

N_CHAINS = 150
DEVICE = "cuda:1"
BATCH = 8
E_MAX = 0.15
EDGE_POTENTIAL = 0.4
EDGE_WIDTH = 1.0
KINK_HALF = 3.0
EDGE_HALF = 2.0

N_SAMPLE = 75
SEED = 12345
TIME_BUDGET = 25 * 60  # seconds

LAM_SV = [0.25, 0.5, 1.0, 1.5, 2.0]        # meV
LAM_R = [0.0, 0.1, 0.3, 0.5, 1.0]          # meV
LAM_INT = [0.02, 0.042, 0.08]              # meV
DELTA0 = [0.05, 0.1, 0.2]                  # eV
WIDTH = [0.15, 0.5, 1.0]                   # nm

BASELINE = dict(lam_sv=0.5, lam_R=0.1, lam_int=0.042, delta0=0.1, width=0.15)


def main():
    t_start = time.time()
    grid = list(itertools.product(LAM_SV, LAM_R, LAM_INT, DELTA0, WIDTH))
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(grid), size=N_SAMPLE, replace=False)
    configs = [grid[i] for i in idx]

    # Make sure the baseline is present exactly once.
    base_tuple = (BASELINE["lam_sv"], BASELINE["lam_R"],
                  BASELINE["lam_int"], BASELINE["delta0"],
                  BASELINE["width"])
    if base_tuple not in configs:
        configs[0] = base_tuple
    else:
        configs.remove(base_tuple)
        configs.insert(0, base_tuple)

    model0, _ = blg.build_model(n_chains=N_CHAINS)
    y0 = 0.5 * (model0.system.y.min() + model0.system.y.max())

    rows = []
    for n, (lsv, lr, li, d0, w) in enumerate(configs):
        if time.time() - t_start > TIME_BUDGET:
            print(f"time budget reached after {n} configs, stopping")
            break
        params = dict(blg.PARAMS)
        params["lam_sv"] = lsv * 1e-3
        params["lam_R"] = lr * 1e-3
        params["lam_int"] = li * 1e-3

        model, lat = oc.build(
            N_CHAINS, params,
            mass_profile=blg.single_kink(d0, w, y0=y0),
            edge_potential=EDGE_POTENTIAL, edge_width=EDGE_WIDTH,
        )
        recs = oc.analyze(
            model, lat, [oc.K_POINT, oc.K_PRIME], device=DEVICE,
            batch=BATCH, e_max=E_MAX, kink_half=KINK_HALF,
            edge_half=EDGE_HALF, y0=y0,
        )
        m = oc.metrics([recs[0]], [recs[1]])

        row = dict(
            config=n,
            lam_sv_meV=lsv, lam_R_meV=lr, lam_int_meV=li,
            delta0_eV=d0, width_nm=w,
            is_baseline=int((lsv, lr, li, d0, w) == base_tuple),
        )
        row.update(m)
        rows.append(row)
        print(
            f"[{n+1:2d}/{len(configs)}] lsv={lsv:<4} lR={lr:<3} li={li:<5} "
            f"D0={d0:<4} w={w:<4} | ds={m['ds_K']:.3f} pur={m['purity_K']:.3f} "
            f"Pk={m['Pkink_K']:.3f} Pe={m['Pedge_K']:.3f} "
            f"val={m['valley']:.3f} score={m['score']:.3f} "
            f"({time.time() - t_start:.0f}s)"
        )

    oc.save_rows(rows, HERE / "search_results.json")
    print(f"\nsaved {len(rows)} rows to {HERE / 'search_results.json'}")
    print(f"total time {time.time() - t_start:.1f} s")


if __name__ == "__main__":
    main()
