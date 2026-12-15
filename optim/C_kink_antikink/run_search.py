"""
Kink-antikink geometry optimization for spin/valley filtering.

Fixed: 150 chains, edge_potential=0.4 eV, edge_width=1 nm, y0 at ribbon middle.
Search: W (nm) x wall width w (nm) x Delta0 (eV) x lambda_SV (meV), lambda_R=0.1 meV.

For each configuration the spectrum is computed at K and K' only (GPU batched
solver, complex128, cuda:1).  Masks:
  - global kink mask: |y - y0| < W/2 + 3 nm  (covers both walls and the domain)
  - Pwall_L = |y - (y0 - W/2)| < 3 nm, Pwall_R = |y - (y0 + W/2)| < 3 nm

Global figures of merit come from optim_common.metrics; the per-wall near-gap
doublet uses optim_common.near_gap_doublet with pkey=Pwall_L / Pwall_R at both
valleys.

Usage:
  python optim/C_kink_antikink/run_search.py [--limit N] [--tag name]
"""

import argparse
import itertools
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

import optim_common as oc  # noqa: E402
import blg_ribbon_model as blg  # noqa: E402

N_CHAINS = 150
EDGE_POT = 0.40
EDGE_WIDTH = 1.0
DEVICE = "cuda:1"
BATCH = 8
E_MAX = 0.15
WALL_HALF = 3.0

WS = [2.0, 4.0, 6.0, 8.0, 12.0, 20.0]
WIDTHS = [0.15, 0.5, 1.0]
DELTA0S = [0.05, 0.1, 0.2]
LAMSV = [0.5e-3, 1.0e-3]
LAMR = 0.1e-3

DOUBLET_KEYS = ("E_mean", "ds", "purity", "Pkink", "Pedge", "S_low")


def grid():
    return list(itertools.product(WS, WIDTHS, DELTA0S, LAMSV))


def per_wall(row, rec, valley):
    for wall in ("L", "R"):
        d = oc.near_gap_doublet(rec, pkey=f"Pwall_{wall}")
        for key in DOUBLET_KEYS:
            row[f"{wall}_{valley}_{key}"] = np.nan if d is None else d[key]


def run_one(W, width, delta0, lam_sv):
    t0 = time.time()
    params = dict(blg.PARAMS)
    params["lam_sv"] = lam_sv
    params["lam_R"] = LAMR
    model0, _ = blg.build_model(n_chains=N_CHAINS, params=params)
    y0 = 0.5 * (model0.system.y.min() + model0.system.y.max())
    ymin, ymax = model0.system.y.min(), model0.system.y.max()

    model, lat = oc.build(
        N_CHAINS,
        params=params,
        mass_profile=blg.kink_antikink(delta0, W, wall_width=width, y0=y0),
        edge_potential=EDGE_POT,
        edge_width=EDGE_WIDTH,
    )
    names, y, layer, up = blg.site_data(model, lat)
    masks = {
        "Pwall_L": np.abs(y - (y0 - W / 2.0)) < WALL_HALF,
        "Pwall_R": np.abs(y - (y0 + W / 2.0)) < WALL_HALF,
    }
    t_build = time.time() - t0

    recs = oc.analyze(
        model, lat, [oc.K_POINT, oc.K_PRIME],
        device=DEVICE, batch=BATCH, e_max=E_MAX,
        kink_half=W / 2.0 + WALL_HALF, y0=y0,
        extra_masks=masks,
    )
    recK = oc.record_at(recs, oc.K_POINT)
    recKp = oc.record_at(recs, oc.K_PRIME)

    row = dict(W=W, wall_width=width, delta0=delta0, lam_sv=lam_sv, lam_R=LAMR)
    row.update(oc.metrics(recs, recs))
    per_wall(row, recK, "K")
    per_wall(row, recKp, "Kp")

    def prod(v):
        a, b = row.get(f"L_{v}_S_low", np.nan), row.get(f"R_{v}_S_low", np.nan)
        return np.nan if not (np.isfinite(a) and np.isfinite(b)) else a * b

    row["spin_product_K"] = prod("K")
    row["spin_product_Kp"] = prod("Kp")
    row["n_states_K"] = int(len(recK["E"]))
    row["n_states_Kp"] = int(len(recKp["E"]))
    row["t_build_s"] = t_build
    row["t_total_s"] = time.time() - t0
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default="search")
    args = ap.parse_args()

    configs = grid()
    if args.limit:
        configs = configs[: args.limit]
    rows = []
    t_start = time.time()
    for i, (W, width, delta0, lam_sv) in enumerate(configs):
        row = run_one(W, width, delta0, lam_sv)
        rows.append(row)
        print(
            f"[{i+1}/{len(configs)}] W={W:4.1f} w={width:<4} d0={delta0:<4} "
            f"lsv={lam_sv*1e3:.1f}  score={row['score']:.4g} "
            f"ds_K={row['ds_K']:.3g} pk={row['Pkink_K']:.2f} "
            f"pe={row['Pedge_K']:.2f}  t={row['t_total_s']:.1f}s "
            f"(build {row['t_build_s']:.1f}s)",
            flush=True,
        )
        if (i + 1) % 10 == 0:
            oc.save_rows(rows, HERE / f"{args.tag}_partial.json")
    oc.save_rows(rows, HERE / f"{args.tag}.json")
    print(f"done: {len(rows)} configs in {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
