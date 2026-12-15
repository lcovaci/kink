"""
Diagnostic: layer-selective SOC (bottom) + magnetic exchange (top) on the
200-chain kink-antikink filter.  Prints valley metrics for a few layer
assignments before the full optimization.
"""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blg_ribbon_model as blg
import optim_common as oc
import layered_model as lm

DEVICE = "cuda:1"
N_CHAINS = 200
W_DOMAIN = 4.0
W_WALL = 1.0
DELTA0 = 0.2
EDGE_POT = 0.40
KINK_HALF = 3.0
E_MAX = 0.20
N_LEVELS = 4


def geometry():
    m0, _ = oc.build(N_CHAINS)
    ymin, ymax = m0.system.y.min(), m0.system.y.max()
    return ymin, ymax, 0.5 * (ymin + ymax)


YMIN, YMAX, Y0 = geometry()


def evaluate(label, layer_params, dz=0.0, dz_layer="top"):
    lat = lm.build_lattice_layered(layer_params)
    mods = [lm.exchange_modifier(dz, dz_layer)] if dz else []
    mass = blg.kink_antikink(DELTA0, W_DOMAIN, wall_width=W_WALL, y0=Y0)
    model, lat = oc.build(
        N_CHAINS, mass_profile=mass, edge_potential=EDGE_POT,
        edge_width=1.0, modifiers=mods, lattice=lat,
    )
    names, y, layer, up = blg.site_data(model, lat)
    top = np.array(layer, dtype=bool)
    extra = {"Ptop": top, "Pbot": ~top}
    out = {}
    for tag, k in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        rec = oc.analyze(
            model, lat, [k], device=DEVICE, batch=2, e_max=E_MAX,
            kink_half=KINK_HALF, edge_half=2.0, y0=Y0,
            extra_masks=extra,
        )[0]
        idx = np.where(rec["Pkink"] >= 0.15)[0]
        idx = idx[np.argsort(rec["E"][idx])][:N_LEVELS]
        out[tag] = dict(E=rec["E"][idx], S=rec["S"][idx],
                        Pk=rec["Pkink"][idx], Pe=rec["Pedge"][idx],
                        Pt=rec["Ptop"][idx], Pb=rec["Pbot"][idx])
    EK, EKp = out["K"]["E"], out["Kp"]["E"]
    dsK = abs(EK[1] - EK[0])
    dsKp = abs(EKp[1] - EKp[0])
    purK = min(abs(out["K"]["S"][0]), abs(out["K"]["S"][1]))
    purKp = min(abs(out["Kp"]["S"][0]), abs(out["Kp"]["S"][1]))
    vmet = np.mean([abs(EK[i] - EKp[i]) for i in range(N_LEVELS)])
    print(f"\n{label}")
    print(f"  K  E: {np.round(EK*1e3,2)}  S: {np.round(out['K']['S'],2)}")
    print(f"  K' E: {np.round(EKp*1e3,2)}  S: {np.round(out['Kp']['S'],2)}")
    print(f"  lowest pair layer weight top/bottom at K: "
          f"{out['K']['Pt'][:2].round(2)} / {out['K']['Pb'][:2].round(2)}")
    print(f"  ds K/K'={dsK*1e3:.2f}/{dsKp*1e3:.2f}  purity={purK:.2f}/{purKp:.2f}"
          f"  V_metric={vmet*1e3:.2f} meV  Pk={out['K']['Pk'][:2].mean():.2f}"
          f"  Pe={out['K']['Pe'][:2].max():.3f}")
    return out


def main():
    base = dict(lm.DEFAULT_LAYER_PARAMS)
    soc_top = dict(lam_R_top=0.3e-3, lam_sv_top=2.0e-3, lam_int_top=0.02e-3,
                   lam_R_bottom=0.0, lam_sv_bottom=0.0,
                   lam_int_bottom=0.02e-3)
    soc_bot = dict(lam_R_top=0.0, lam_sv_top=0.0, lam_int_top=0.02e-3,
                   lam_R_bottom=0.3e-3, lam_sv_bottom=2.0e-3,
                   lam_int_bottom=0.02e-3)
    evaluate("SOC top (reference, no exchange)", soc_top)
    evaluate("SOC bottom (no exchange)", soc_bot)
    for dz in (4, 8, 16):
        evaluate(f"SOC top + top exchange dz={dz} meV", soc_top, dz=dz*1e-3)
    for dz in (4, 8, 16):
        evaluate(f"SOC bottom + top exchange dz={dz} meV", soc_bot, dz=dz*1e-3)
    for dz in (4, 8, 16):
        evaluate(f"SOC top + bottom exchange dz={dz} meV", soc_top, dz=dz*1e-3,
                 dz_layer="bottom")


if __name__ == "__main__":
    main()
