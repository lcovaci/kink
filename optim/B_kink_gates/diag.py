"""Diagnostic: list wall states at K for a few configurations."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

import common as C
import optim_common as oc

CFGS = [
    C.base_config(dV=0.0),
    C.base_config(V_gate=100.0, dV=100.0, mode="top"),
    C.base_config(V_gate=100.0, dV=100.0, mode="sym", F=50.0),
    C.base_config(V_gate=100.0, dV=100.0, mode="sym", F=50.0, w=0.5, V_edge=0.8),
]


def main():
    for cfg in CFGS:
        recs = C.run_config(cfg, [oc.K_POINT])
        rec = recs[0]
        order = np.argsort(rec["E"])
        print("=" * 100)
        print(C.config_id(cfg))
        print(f"{'E(eV)':>10s} {'S':>8s} {'Pkink':>8s} {'Pedge':>8s}")
        for i in order:
            if rec["Pkink"][i] < 0.05 and rec["Pedge"][i] < 0.05:
                continue
            print(
                f"{rec['E'][i]:10.5f} {rec['S'][i]:8.3f} "
                f"{rec['Pkink'][i]:8.3f} {rec['Pedge'][i]:8.3f}"
            )
        d = oc.near_gap_doublet(rec)
        print("doublet:", d)


if __name__ == "__main__":
    main()
