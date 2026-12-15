"""
Full dispersion of the overall synthesis winner:
kink-antikink W=4 nm, w=1 nm, Delta0=0.2 eV, lambda_SV=2 meV,
lambda_R=0.3 meV, lambda_int=0.02 meV, 200 chains, V_edge=0.4 eV.

Outputs optim/synthesis_best_dispersion.png / .npz.
"""

import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import blg_ribbon_model as blg
import optim_common as oc

HERE = pathlib.Path(__file__).resolve().parent
DEVICE = "cuda:1"
N_CHAINS = 200
Q_MAX = 0.5
N_Q = 101
E_MAX = 0.15
WALL_HALF = 3.0


def main():
    t0 = time.time()
    p = dict(blg.PARAMS)
    p.update(lam_sv=2.0e-3, lam_R=0.3e-3, lam_int=0.02e-3)
    m0, _ = oc.build(N_CHAINS)
    y0 = 0.5 * (m0.system.y.min() + m0.system.y.max())
    mass = blg.kink_antikink(0.2, 4.0, wall_width=1.0, y0=y0)
    model, lat = oc.build(
        N_CHAINS, params=p, mass_profile=mass, edge_potential=0.4,
        edge_width=1.0,
    )
    names, y, layer, up = blg.site_data(model, lat)
    extra = {
        "Pwall_L": np.abs(y - (y0 - 2.0)) < WALL_HALF,
        "Pwall_R": np.abs(y - (y0 + 2.0)) < WALL_HALF,
    }
    qs = np.linspace(-Q_MAX, Q_MAX, N_Q)

    data = {}
    for tag, kc in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        recs = oc.analyze(
            model, lat, kc + qs, device=DEVICE, batch=8, e_max=E_MAX,
            kink_half=WALL_HALF, edge_half=2.0, y0=y0, extra_masks=extra,
        )
        q = np.concatenate([np.full(len(r["E"]), r["k"] - kc) for r in recs])
        e = np.concatenate([r["E"] for r in recs])
        s = np.concatenate([r["S"] for r in recs])
        pk = np.concatenate([r["Pkink"] for r in recs])
        pe = np.concatenate([r["Pedge"] for r in recs])
        pl = np.concatenate([r["Pwall_L"] for r in recs])
        pr = np.concatenate([r["Pwall_R"] for r in recs])
        data[tag] = dict(q=q, E=e, S=s, Pkink=pk, Pedge=pe, PL=pl, PR=pr)
        print(f"{tag}: {len(q)} states, {time.time() - t0:.1f} s")

    np.savez(
        HERE / "synthesis_best_dispersion.npz",
        q=qs,
        **{f"{tag}_{k}": v for tag, d in data.items() for k, v in d.items()},
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.0), sharey=True,
                             constrained_layout=True)
    for ax, tag, title in ((axes[0], "K", "K valley"),
                           (axes[1], "Kp", r"K$'$ valley")):
        d = data[tag]
        loc = np.clip((d["Pkink"] - 0.10) / 0.35, 0.0, 1.0)
        sc = ax.scatter(
            d["q"], d["E"], c=d["S"], s=3.0 + 27.0 * loc,
            cmap="RdBu_r", vmin=-1, vmax=1, linewidths=0.15,
            edgecolors="0.35", rasterized=True,
        )
        ax.axhline(0.0, color="0.6", lw=0.6)
        ax.axvline(0.0, color="0.75", lw=0.6, ls=":")
        ax.set_xlabel(r"$q$ (nm$^{-1}$)")
        ax.set_title(title)
        ax.set_xlim(-Q_MAX, Q_MAX)
        ax.set_ylim(-E_MAX, E_MAX)
    axes[0].set_ylabel("E (eV)")
    cbar = fig.colorbar(sc, ax=axes, fraction=0.03, pad=0.02)
    cbar.set_label(r"$\langle s_z \rangle$")
    fig.suptitle(
        "Synthesis winner: kink-antikink W=4 nm, w=1 nm, "
        r"$\Delta_0$=0.2 eV, $\lambda_{SV}$=2 meV, $\lambda_R$=0.3 meV, "
        "200 chains",
        fontsize=9.5,
    )
    fig.savefig(HERE / "synthesis_best_dispersion.png", dpi=300,
                bbox_inches="tight")
    print("saved", HERE / "synthesis_best_dispersion.png")
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
