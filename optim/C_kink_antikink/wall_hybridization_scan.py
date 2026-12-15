"""
Inter-wall hybridization versus domain width W.

Fixed w=0.5 nm, Delta0=0.1 eV, lambda_SV=1 meV, lambda_R=0.1 meV, at K.
For each W, all states with |E|<=0.12 eV and wall weight
Pwall_L+Pwall_R >= 0.25 are recorded with their left/right wall weights.

colour = Pwall_L/(Pwall_L+Pwall_R)  (blue = left wall, red = right wall)
size   = Pwall_L+Pwall_R

Outputs: wall_hybridization_scan.png / _data.npz
"""

import sys, pathlib
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

import optim_common as oc  # noqa: E402
import blg_ribbon_model as blg  # noqa: E402

WS = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 26.0]
WALL_HALF = 3.0
E_MAX = 0.12


def main():
    params = dict(blg.PARAMS)
    params["lam_sv"] = 1.0e-3
    params["lam_R"] = 0.1e-3
    model0, _ = blg.build_model(n_chains=150, params=params)
    y0 = 0.5 * (model0.system.y.min() + model0.system.y.max())

    Ws, Es, Ss, PLs, PRs = [], [], [], [], []
    for W in WS:
        model, lat = oc.build(
            150, params=params,
            mass_profile=blg.kink_antikink(0.1, W, wall_width=0.5, y0=y0),
            edge_potential=0.4, edge_width=1.0,
        )
        names, y, layer, up = blg.site_data(model, lat)
        masks = {"Pwall_L": np.abs(y - (y0 - W / 2)) < WALL_HALF,
                 "Pwall_R": np.abs(y - (y0 + W / 2)) < WALL_HALF}
        recs = oc.analyze(model, lat, [oc.K_POINT], device="cuda:1", batch=8,
                          e_max=E_MAX, kink_half=W / 2 + WALL_HALF, y0=y0,
                          extra_masks=masks)
        r = recs[0]
        tot = r["Pwall_L"] + r["Pwall_R"]
        sel = tot >= 0.25
        Ws.extend([W] * int(sel.sum()))
        Es.extend(r["E"][sel])
        Ss.extend(r["S"][sel])
        PLs.extend(r["Pwall_L"][sel])
        PRs.extend(r["Pwall_R"][sel])
        print(f"W={W:4.1f}: {int(sel.sum())} wall states", flush=True)

    Ws, Es, Ss, PLs, PRs = map(np.array, (Ws, Es, Ss, PLs, PRs))
    np.savez(HERE / "wall_hybridization_scan_data.npz",
             W=Ws, E=Es, S=Ss, Pwall_L=PLs, Pwall_R=PRs)

    share = PLs / np.clip(PLs + PRs, 1e-12, None)
    size = 6.0 + 90.0 * np.clip((PLs + PRs - 0.25) / 0.75, 0.0, 1.0)

    plt.rcParams.update({"font.size": 10, "axes.linewidth": 0.8})
    fig, ax = plt.subplots(figsize=(7.6, 5.2), constrained_layout=True)
    sc = ax.scatter(Ws, Es * 1e3, c=share, s=size, cmap="coolwarm",
                    vmin=0, vmax=1, edgecolors="0.3", linewidths=0.3)
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_xlabel(r"$W$ (nm)")
    ax.set_ylabel("E (meV)")
    ax.set_title(r"Wall states at $K$: inter-wall hybridization vs $W$"
                 "\n" r"($w$=0.5 nm, $\Delta_0$=0.1 eV, $\lambda_{SV}$=1 meV)")
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label(r"$P_L/(P_L+P_R)$   (blue = left wall, red = right wall)")
    for s, lab in ((6 + 90 * 0.25, "25%"), (6 + 90 * 1.0, "100%")):
        ax.scatter([], [], s=s, c="0.6", edgecolors="0.3", label=rf"wall weight {lab}")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    fig.savefig(HERE / "wall_hybridization_scan.png", dpi=300)
    print("saved", HERE / "wall_hybridization_scan.png")


if __name__ == "__main__":
    main()
