"""
Exploration of a kink-antikink defined by an INTERLAYER POTENTIAL instead
of the staggered sublattice mass.

  U(y) = U0 * [tanh((y-y0+W/2)/w) - tanh((y-y0-W/2)/w) - 1]
  top layer onsite += U(y)/2,  bottom layer onsite -= U(y)/2

The two domains have opposite layer polarization (+U0 / -U0); U0 = 0.2 eV
gives a bulk gap of 0.2 eV at K (within the 8-band model with Delta_d =
19 meV and gamma1 = 378 meV).  No staggered mass is used (Delta0 = 0).
"""

import pathlib
import sys

import numpy as np
import pybinding as pb

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blg_ribbon_model as blg
import optim_common as oc
import layered_model as lm

DEVICE = "cuda:1"
N_CHAINS = 200
E_MAX = 0.20
KINK_HALF = 3.0


def interlayer_kink_modifier(U0, y0, W, w, layer_params=None):
    @pb.onsite_energy_modifier
    def interlayer(energy, y, sub_id):
        name = str(sub_id)
        profile = U0 * (
            np.tanh((y - y0 + W / 2.0) / w)
            - np.tanh((y - y0 - W / 2.0) / w) - 1.0
        )
        if "1" in name:
            energy += profile / 2.0
        elif "2" in name:
            energy -= profile / 2.0
        return energy

    return interlayer


def build_il_kink(U0=0.2, W=6.0, w=0.5, lsv_mev=10.0, lr_mev=0.0,
                  dz_mev=0.0, edge_pot=0.4, n=N_CHAINS):
    """Kink-antikink from the interlayer potential profile; no mass."""
    m0, _ = oc.build(n)
    y0 = 0.5 * (m0.system.y.min() + m0.system.y.max())
    lp = dict(lam_int_top=0.0, lam_sv_top=0.0, lam_R_top=0.0,
              lam_int_bottom=0.02e-3, lam_sv_bottom=lsv_mev * 1e-3,
              lam_R_bottom=lr_mev * 1e-3, U=0.0)
    lat = lm.build_lattice_layered(lp)
    mods = [interlayer_kink_modifier(U0, y0, W, w)]
    if dz_mev:
        mods.append(lm.exchange_modifier(dz_mev * 1e-3, "top"))
    model, lat = oc.build(
        n, mass_profile=None, edge_potential=edge_pot, edge_width=1.0,
        modifiers=mods, lattice=lat,
    )
    return model, lat, y0


def main():
    y0 = 0.5 * (oc.build(N_CHAINS)[0].system.y.min()
                + oc.build(N_CHAINS)[0].system.y.max())
    for (U0, W, w) in ((0.2, 6.0, 0.5), (0.2, 4.0, 0.5), (0.2, 8.0, 0.5),
                       (0.2, 6.0, 1.0)):
        model, lat, y0 = build_il_kink(U0=U0, W=W, w=w)
        names, y, layer, up = blg.site_data(model, lat)
        top = np.array(layer, dtype=bool)
        wall = ((np.abs(y - (y0 - W / 2)) < KINK_HALF)
                | (np.abs(y - (y0 + W / 2)) < KINK_HALF))
        central = np.abs(y - y0) < W / 2
        for tag, k in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
            rec = oc.analyze(
                model, lat, [k], device=DEVICE, batch=2, e_max=E_MAX,
                kink_half=KINK_HALF, edge_half=2.0, y0=y0,
                kink_centers=[y0 - W / 2, y0 + W / 2],
                extra_masks={"Ptop": top, "Pcentral": central},
            )[0]
            print(f"\nU0={U0} W={W} w={w} {tag}: states |E|<=0.2, sorted by |Pkink| desc")
            idx = np.argsort(-rec["Pkink"])[:12]
            for j in idx:
                print("  E=%+7.2f meV  Pk=%.3f Pe=%.3f Ptop=%.2f Pcent=%.2f S=%+.2f"
                      % (rec["E"][j] * 1e3, rec["Pkink"][j], rec["Pedge"][j],
                         rec["Ptop"][j], rec["Pcentral"][j], rec["S"][j]))


if __name__ == "__main__":
    main()
