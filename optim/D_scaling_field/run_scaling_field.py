"""Size scaling, in-plane field, layer-selective gate and disorder
robustness for the best filtering configuration (single kink).

Baseline: Delta0 = 0.1 eV, w = 0.5 nm, lambda_sv = 0.5 meV,
lambda_R = 0.1 meV, lambda_int = 0.042 meV, edge_potential = 0.4 eV,
edge_width = 1 nm, y0 at the ribbon middle.  Metrics at K and K' with
e_max = 0.15 eV, batch = 8, GPU device 'cuda:0'.

Run from the project root:
    python optim/D_scaling_field/run_scaling_field.py [--sections 1,2,3,4]
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pybinding as pb

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import optim_common as oc
import blg_ribbon_model as blg

# ----------------------------------------------------------------- parameters
LAM_SV = 0.5e-3
LAM_R = 0.1e-3
LAM_INT = 0.042e-3
DELTA0 = 0.1
WALL_W = 0.5
EDGE_POT = 0.4
EDGE_W = 1.0
E_MAX = 0.15
BATCH = 8
DEVICE = "cuda:0"
KS = [oc.K_POINT, oc.K_PRIME]

V_GATE = 0.050
GATE_W = 2.0

SIZES = (100, 150, 200)
FIELDS = (0.0, 10.0, 25.0, 50.0)          # meV/nm
DVS = (0.0, 50.0, 100.0)                  # meV common-mode step (top layer)
SIGMAS = (0.0, 5.0, 10.0, 20.0)           # meV Gaussian Anderson disorder
N_REAL = 5
BASE_SEED = 20261215

METRIC_KEYS = (
    "ds_K", "purity_K", "Pkink_K", "Pedge_K", "S_low_K",
    "ds_Kp", "purity_Kp", "Pkink_Kp", "Pedge_Kp", "S_low_Kp",
    "valley", "score",
    "ds_K_strict", "ds_Kp_strict",
)


def base_params(U=None):
    p = dict(blg.PARAMS)
    p["lam_sv"] = LAM_SV
    p["lam_R"] = LAM_R
    p["lam_int"] = LAM_INT
    if U is not None:
        p["U"] = U
    return p


def y0_of(n_chains):
    m, _ = oc.build(n_chains)
    ys = m.system.y
    return 0.5 * (float(ys.min()) + float(ys.max()))


def field_modifier(F, y0):
    @pb.onsite_energy_modifier
    def mod(energy, y):
        return energy + F * (y - y0)
    return mod


def gate_modifier(dv, y0, v_gate=V_GATE, wall=GATE_W):
    @pb.onsite_energy_modifier
    def mod(energy, y, sub_id):
        name = str(sub_id)
        s = np.tanh((y - y0) / wall)
        U = 2.0 * v_gate * s
        Vcm = dv * (1.0 + s) / 2.0
        if "1" in name:
            energy += U / 2.0 + Vcm
        elif "2" in name:
            energy -= U / 2.0
        return energy
    return mod


def anderson_modifier(names, y, sigma, rng, spin_independent=True):
    """Gaussian onsite disorder.

    ``spin_independent=True`` (default, standard Anderson disorder) draws
    one value per spatial orbital and applies it to both spin components,
    which keeps the model time-reversal symmetric.  ``False`` draws an
    independent value for every spin-orbital (magnetic disorder).
    """
    def orbital(name):
        return name[:-1] if spin_independent else name

    keys = sorted({(orbital(n), round(float(yy), 6))
                   for n, yy in zip(names, y)})
    vals = rng.normal(0.0, sigma, size=len(keys))
    lookup = dict(zip(keys, vals))
    groups = {}
    for key in sorted({k for k, _ in keys}):
        ys = np.array([yy for k, yy in keys if k == key])
        groups[key] = (ys, np.array([lookup[(key, yy)] for yy in ys]))

    @pb.onsite_energy_modifier
    def mod(energy, y, sub_id):
        key = orbital(str(sub_id))
        ys, vs = groups[key]
        idx = np.clip(np.searchsorted(ys, np.round(
            np.asarray(y, dtype=np.float64), 6)), 0, len(vs) - 1)
        return energy + vs[idx].astype(energy.dtype)
    return mod


def evaluate(n_chains, F=0.0, dv=None, U=None, sigma=0.0, seed=BASE_SEED,
             e_max=E_MAX, spin_independent=True):
    """Build one configuration and return its filtering metrics."""
    t0 = time.time()
    y0 = y0_of(n_chains)
    mods = []
    if F:
        mods.append(field_modifier(F * 1e-3, y0))     # meV/nm -> eV/nm
    if dv is not None:
        mods.append(gate_modifier(dv * 1e-3, y0))
    if sigma > 0:
        base, lat0 = oc.build(n_chains)
        names, y, _, _ = blg.site_data(base, lat0)
        rng = np.random.default_rng(seed)
        mods.append(anderson_modifier(names, y, sigma * 1e-3, rng,
                                      spin_independent=spin_independent))
    model, lat = oc.build(
        n_chains, params=base_params(U),
        mass_profile=blg.single_kink(DELTA0, WALL_W, y0=y0),
        edge_potential=EDGE_POT, edge_width=EDGE_W, modifiers=mods,
    )
    recs = oc.analyze(model, lat, KS, device=DEVICE, batch=BATCH,
                      e_max=e_max, y0=y0)
    m = oc.metrics(recs, recs)
    # Strict variant: require the two members to be a genuine near-degenerate
    # pair (split <= 2 meV) so levels from adjacent doublets cannot be mixed.
    for tag, kt in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        d = oc.near_gap_doublet(oc.record_at(recs, kt), max_split=2e-3)
        m[f"ds_{tag}_strict"] = np.nan if d is None else d["ds"]
    m["_seconds"] = time.time() - t0
    return m


def run_section1():
    rows = []
    for n in SIZES:
        m = evaluate(n)
        rows.append(dict(section="size", n_chains=n, **m))
        print(f"[size] n={n}: score={m['score']:.4f} "
              f"ds={m['ds_K']:.4f} Pk={m['Pkink_K']:.3f} "
              f"Pe={m['Pedge_K']:.4f} ({m['_seconds']:.1f}s)")
    return rows


def run_section2():
    rows = []
    for F in FIELDS:
        m = evaluate(150, F=F)
        rows.append(dict(section="field", n_chains=150, F_meV_nm=F, **m))
        print(f"[field] F={F:.0f} meV/nm: score={m['score']:.4f} "
              f"ds={m['ds_K']:.4f} Pk={m['Pkink_K']:.3f} "
              f"Pe={m['Pedge_K']:.4f} ({m['_seconds']:.1f}s)")
    # reference: same geometry without the gate (U default)
    m = evaluate(150)
    rows.append(dict(section="field_ref", n_chains=150, F_meV_nm=0.0, **m))
    return rows


def run_section3():
    rows = []
    # U = 0 as in the layer-selective reference script: the split gate
    # supplies the layer potential.
    m = evaluate(150, U=0.0)
    rows.append(dict(section="gate_control", n_chains=150, dV_meV=None,
                     V_gate_meV=0.0, U=0.0, **m))
    print(f"[gate] no gate, U=0: score={m['score']:.4f} "
          f"ds={m['ds_K']:.4f} Pk={m['Pkink_K']:.3f} "
          f"Pe={m['Pedge_K']:.4f} ({m['_seconds']:.1f}s)")
    for dv in DVS:
        m = evaluate(150, dv=dv, U=0.0)
        rows.append(dict(section="gate", n_chains=150, dV_meV=dv,
                         V_gate_meV=V_GATE * 1e3, U=0.0, **m))
        print(f"[gate] dV={dv:.0f} meV: score={m['score']:.4f} "
              f"ds={m['ds_K']:.4f} Pk={m['Pkink_K']:.3f} "
              f"Pe={m['Pedge_K']:.4f} ({m['_seconds']:.1f}s)")
    return rows


def run_section4():
    rows = []
    for sigma in SIGMAS:
        for r in range(N_REAL):
            seed = BASE_SEED + 1000 * int(sigma) + r
            m = evaluate(150, sigma=sigma, seed=seed)
            rows.append(dict(section="disorder", n_chains=150, sigma_meV=sigma,
                             realization=r, seed=seed, **m))
            print(f"[disorder] sigma={sigma:.0f} meV r={r}: "
                  f"score={m['score']:.4f} ds={m['ds_K']:.4f} "
                  f"Pk={m['Pkink_K']:.3f} Pe={m['Pedge_K']:.4f} "
                  f"({m['_seconds']:.1f}s)")
    # summary mean +/- std over realizations
    summary = []
    for sigma in SIGMAS:
        sel = [r for r in rows if r["sigma_meV"] == sigma]
        s = dict(section="disorder_summary", sigma_meV=sigma, n_real=len(sel))
        for key in METRIC_KEYS:
            v = np.array([r[key] for r in sel], dtype=float)
            s[key + "_mean"] = float(np.nanmean(v))
            s[key + "_std"] = float(np.nanstd(v))
        summary.append(s)
    return rows, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", default="1,2,3,4")
    args = ap.parse_args()
    secs = {s.strip() for s in args.sections.split(",")}
    t0 = time.time()
    all_rows = []
    if "1" in secs:
        all_rows += run_section1()
    if "2" in secs:
        all_rows += run_section2()
    if "3" in secs:
        all_rows += run_section3()
    if "4" in secs:
        drows, summary = run_section4()
        all_rows += drows
        oc.save_rows(summary, HERE / "disorder_summary.json")
    oc.save_rows(all_rows, HERE / "results_scaling_field.json")
    print(f"total {time.time() - t0:.1f} s; saved {HERE/'results_scaling_field.json'}")


if __name__ == "__main__":
    main()
