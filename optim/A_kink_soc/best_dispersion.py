"""
Full dispersion of the best SOC configuration from the random search.

q in [-0.5, 0.5] nm^-1, 101 points around each valley (K and K').
Encoding as in the earlier kink plots:
  colour = <s_z>, marker size = wall weight P_kink.

Outputs:
  best_dispersion.npz
  best_dispersion.png
"""

import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import blg_ribbon_model as blg
import optim_common as oc

HERE = pathlib.Path(__file__).resolve().parent

N_CHAINS = 150
DEVICE = "cuda:1"
BATCH = 8
EDGE_POTENTIAL = 0.4
EDGE_WIDTH = 1.0
KINK_HALF = 3.0
EDGE_HALF = 2.0
Q_MAX = 0.5
N_Q = 101
E_MAX = 0.40

S_MIN = 3.0
S_MAX = 30.0
LOC_OFFSET = 0.12
LOC_SCALE = 0.28


def main():
    t0 = time.time()
    best = json.loads((HERE / "best_config.json").read_text())
    params = dict(blg.PARAMS)
    params["lam_sv"] = best["lam_sv_meV"] * 1e-3
    params["lam_R"] = best["lam_R_meV"] * 1e-3
    params["lam_int"] = best["lam_int_meV"] * 1e-3

    model0, _ = blg.build_model(n_chains=N_CHAINS)
    y0 = 0.5 * (model0.system.y.min() + model0.system.y.max())
    model, lat = oc.build(
        N_CHAINS, params,
        mass_profile=blg.single_kink(best["delta0_eV"], best["width_nm"],
                                     y0=y0),
        edge_potential=EDGE_POTENTIAL, edge_width=EDGE_WIDTH,
    )

    qs = np.linspace(-Q_MAX, Q_MAX, N_Q)
    data = {}
    for tag, k0 in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        recs = oc.analyze(
            model, lat, k0 + qs, device=DEVICE, batch=BATCH, e_max=E_MAX,
            kink_half=KINK_HALF, edge_half=EDGE_HALF, y0=y0,
        )
        q_all, e_all, s_all, pk_all, pe_all = [], [], [], [], []
        for q, rec in zip(qs, recs):
            n = len(rec["E"])
            q_all.append(np.full(n, q))
            e_all.append(rec["E"])
            s_all.append(rec["S"])
            pk_all.append(rec["Pkink"])
            pe_all.append(rec["Pedge"])
        data[tag] = tuple(np.concatenate(a) for a in
                          (q_all, e_all, s_all, pk_all, pe_all))
        print(f"{tag}: {len(data[tag][0])} states, {time.time()-t0:.0f}s")

    np.savez(
        HERE / "best_dispersion.npz",
        q=qs, e_max=E_MAX,
        K_q=data["K"][0], K_E=data["K"][1], K_S=data["K"][2],
        K_Pkink=data["K"][3], K_Pedge=data["K"][4],
        Kp_q=data["Kp"][0], Kp_E=data["Kp"][1], Kp_S=data["Kp"][2],
        Kp_Pkink=data["Kp"][3], Kp_Pedge=data["Kp"][4],
        lam_sv_meV=best["lam_sv_meV"], lam_R_meV=best["lam_R_meV"],
        lam_int_meV=best["lam_int_meV"], delta0_eV=best["delta0_eV"],
        width_nm=best["width_nm"], n_chains=N_CHAINS,
        edge_potential=EDGE_POTENTIAL,
    )

    plt.rcParams.update({
        "font.size": 9.5, "axes.labelsize": 10.5, "axes.titlesize": 10.5,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.linewidth": 0.8, "xtick.direction": "in",
        "ytick.direction": "in", "figure.dpi": 120, "savefig.dpi": 300,
    })
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True,
                            constrained_layout=True)
    for ax, tag, title in zip(axes, ("K", "Kp"), ("K", "K'")):
        q, e, s, pk, pe = data[tag]
        loc = np.clip((pk - LOC_OFFSET) / LOC_SCALE, 0.0, 1.0)
        loc[pk < pe] = 0.0
        sizes = S_MIN + (S_MAX - S_MIN) * loc
        sc = ax.scatter(q, e, c=s, s=sizes, cmap="RdBu_r", vmin=-1, vmax=1,
                        linewidths=0.15, edgecolors="0.4", rasterized=True,
                        zorder=3)
        ax.axhline(0.0, color="0.6", lw=0.6)
        ax.axvline(0.0, color="0.75", lw=0.6, ls=":")
        ax.set_xlim(-Q_MAX, Q_MAX)
        ax.set_ylim(-E_MAX, E_MAX)
        ax.set_xlabel(r"$q$ (nm$^{-1}$)")
        ax.set_title(f"{title} valley")
    axes[0].set_ylabel("E (eV)")

    cbar = fig.colorbar(sc, ax=axes, fraction=0.025, pad=0.02,
                        ticks=[-1, -0.5, 0, 0.5, 1])
    cbar.set_label(r"$\langle s_z \rangle$")
    handles = [
        Line2D([], [], marker="o", ls="", markerfacecolor="0.6",
               markeredgecolor="0.4", markersize=np.sqrt(S_MIN),
               label="bulk / edge (min)"),
        Line2D([], [], marker="o", ls="", markerfacecolor="0.6",
               markeredgecolor="0.4", markersize=np.sqrt(0.5 * S_MAX),
               label="kink 50%"),
        Line2D([], [], marker="o", ls="", markerfacecolor="0.6",
               markeredgecolor="0.4", markersize=np.sqrt(S_MAX),
               label="kink 100%"),
    ]
    axes[0].legend(handles=handles, loc="upper left", frameon=False,
                   fontsize=7.5, labelspacing=1.0)
    fig.suptitle(
        f"Best SOC config: {N_CHAINS} chains, "
        rf"$\lambda_{{sv}}$={best['lam_sv_meV']:.2f}, "
        rf"$\lambda_R$={best['lam_R_meV']:.2f}, "
        rf"$\lambda_{{int}}$={best['lam_int_meV']:.3f} meV, "
        rf"$\Delta_0$={best['delta0_eV']:.2f} eV, $w$={best['width_nm']:.2f} nm",
        fontsize=10.5,
    )
    fig.savefig(HERE / "best_dispersion.png", bbox_inches="tight")
    plt.close(fig)
    print(f"saved best_dispersion.png / .npz  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
