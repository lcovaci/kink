"""Timing benchmark for one kink-gate configuration (2 k-points)."""
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pybinding as pb

import blg_ribbon_model as blg
import optim_common as oc


def gate_modifier(y0, wall_width, V_gate, dv, mode):
    @pb.onsite_energy_modifier
    def gates(energy, y, sub_id):
        name = str(sub_id)
        s = np.tanh((y - y0) / wall_width)
        U = 2.0 * V_gate * s
        Vcm = dv * (1.0 + s) / 2.0
        if "1" in name:
            energy += U / 2.0 + Vcm
        elif "2" in name:
            energy -= U / 2.0 + (Vcm if mode == "sym" else 0.0)
        return energy
    return gates


def field_modifier(y0, F):
    @pb.onsite_energy_modifier
    def field(energy, y):
        return energy + F * (y - y0)
    return field


def main():
    t0 = time.time()
    params = dict(blg.PARAMS)
    params["U"] = 0.0
    params["lam_sv"] = 0.5e-3
    params["lam_R"] = 0.1e-3
    params["lam_int"] = 0.042e-3

    n_chains = 150
    model0, _ = blg.build_model(n_chains=n_chains)
    ymin, ymax = model0.system.y.min(), model0.system.y.max()
    y0 = 0.5 * (ymin + ymax)

    mods = [gate_modifier(y0, 0.5, 0.05, 0.05, "sym"), field_modifier(y0, 0.0)]
    model, lat = oc.build(
        n_chains, params=params,
        mass_profile=blg.single_kink(0.1, width=0.5, y0=y0),
        edge_potential=0.4, edge_width=1.0, modifiers=mods,
    )
    t1 = time.time()
    print("build", t1 - t0)
    recs = oc.analyze(model, lat, [oc.K_POINT, oc.K_PRIME],
                      device="cuda:0", batch=8, e_max=0.15, y0=y0)
    t2 = time.time()
    print("analyze", t2 - t1)
    for r in recs:
        print("k", r["k"], "n states", len(r["E"]))
    m = oc.metrics([recs[0]], [recs[1]])
    print(m)
    print("total", time.time() - t0)


if __name__ == "__main__":
    main()
