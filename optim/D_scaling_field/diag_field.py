"""Diagnostic: low-energy wall spectrum at F = 0, 10, 25, 50 meV/nm."""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import blg_ribbon_model as blg
import optim_common as oc
import run_scaling_field as rs

for F in (0.0, 10.0, 25.0, 50.0):
    y0 = rs.y0_of(150)
    model, lat = oc.build(
        150, params=rs.base_params(),
        mass_profile=blg.single_kink(0.1, 0.5, y0=y0),
        edge_potential=0.4, edge_width=1.0,
        modifiers=[rs.field_modifier(F * 1e-3, y0)],
    )
    recs = oc.analyze(model, lat, [oc.K_POINT], device="cuda:0", batch=8,
                      e_max=0.15, y0=y0)
    r = recs[0]
    order = np.argsort(r["E"])
    print(f"\n=== F = {F:.0f} meV/nm (K) ===")
    for i in order:
        if r["Pkink"][i] > 0.1:
            print("  E=%+.5f  S=%+.3f  Pk=%.3f  Pe=%.3f" % (
                r["E"][i], r["S"][i], r["Pkink"][i], r["Pedge"][i]))
