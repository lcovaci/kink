"""
Clean dispersion of the optimized interlayer-potential kink-antikink
with the true 0.2 eV gap and an edge mass that removes the armchair
edge states from the Dirac window.

Configuration (200 chains, GPU complex128):
  U0 = 0.29 eV -> global bulk gap 200.3 meV
       (valence max -89.1 meV, conduction min +111.2 meV)
  kink-antikink W = 8 nm, w = 1.0 nm
  bottom-layer lambda_SV = 10 meV, lambda_R = 0, lambda_int = 0.02 meV
  top-layer exchange Delta_Z = 14.40 meV
  armchair-edge staggered mass m_edge = -3.0 eV over 1 nm
       (A sites +|m|/2, B sites -|m|/2)
  V_edge = 0.4 eV

Outputs:
  interlayer_kink_clean_dispersion.png / _data.npz
  interlayer_kink_clean_metrics.json
"""

import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blg_ribbon_model as blg
import optim_common as oc
import layered_model as lm
import interlayer_kink_model as ikm

HERE = pathlib.Path(__file__).resolve().parent
DEVICE = "cuda:1"
N_CHAINS = 200

U0 = 0.29
LSV = 10.0
W = 8.0
W_WALL = 1.0
DZ = 14.40
EDGE_MASS = -3.0
EDGE_WIDTH = 1.0
EDGE_POT = 0.4
VMIN = -0.08907
CMAX = 0.11124
E_MAX = 0.20


def main():
    t0 = time.time()
    model, lat, y0 = ikm.build_model(
        LSV, W=W, w=W_WALL, dz_mev=DZ, edge_pot=EDGE_POT, n=N_CHAINS,
        U0=U0, edge_mass=EDGE_MASS, edge_width=EDGE_WIDTH,
    )
    names, y, layer, up = blg.site_data(model, lat)
    top = np.array(layer, dtype=bool)

    metrics = dict(U0=U0, W=W, w=W_WALL, lsv_mev=LSV, dz_mev=DZ,
                   edge_mass=EDGE_MASS, edge_width=EDGE_WIDTH,
                   gap_meV=(CMAX - VMIN) * 1e3,
                   vmin_meV=VMIN * 1e3, cmax_meV=CMAX * 1e3)

    # wall doublet at q=0 and q-dispersion both valleys
    qs = np.linspace(-0.4, 0.4, 81)
    data = {}
    for tag, kc in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        recs = oc.analyze(
            model, lat, kc + qs, device=DEVICE, batch=8, e_max=E_MAX,
            kink_half=3.0, edge_half=2.0, y0=y0,
            kink_centers=[y0 - W / 2, y0 + W / 2],
            extra_masks={"Ptop": top},
        )
        for key in ("E", "S", "Pkink", "Pedge"):
            data[f"{tag}_{key}"] = np.concatenate([r[key] for r in recs])
        data[f"{tag}_q"] = np.concatenate(
            [np.full(len(r["E"]), r["k"] - kc) for r in recs])
        # metrics at q=0
        r0 = recs[np.argmin(np.abs(qs))]
        pair = lm.select_wall_doublet(r0, p_min=0.5, max_split=0.035,
                                      e_max=E_MAX)
        metrics[f"ds_{tag}_meV"] = pair["ds"] * 1e3
        metrics[f"centroid_{tag}_meV"] = pair["centroid"] * 1e3
        metrics[f"purity_{tag}"] = pair["purity"]
        metrics[f"Pkink_{tag}"] = pair["Pkink"]
        metrics[f"Pedge_{tag}"] = pair["Pedge"]
        metrics[f"wtop_{tag}"] = pair["Ptop"]
    metrics["centroid_split_meV"] = abs(metrics["centroid_K_meV"]
                                        - metrics["centroid_Kp_meV"])

    # counts inside the true gap
    for tag in ("K", "Kp"):
        E = data[f"{tag}_E"]
        Pk = data[f"{tag}_Pkink"]
        ing = (E > VMIN) & (E < CMAX)
        metrics[f"n_wall_in_gap_{tag}"] = int((ing & (Pk > 0.5)).sum())
        metrics[f"n_weak_in_gap_{tag}"] = int(
            (ing & (Pk >= 0.3) & (Pk <= 0.5)).sum())
        metrics[f"n_nonwall_in_gap_{tag}"] = int((ing & (Pk < 0.3)).sum())

    np.savez(HERE / "interlayer_kink_clean_dispersion_data.npz",
             q=qs, **data)
    (HERE / "interlayer_kink_clean_metrics.json").write_text(
        json.dumps(metrics, indent=1))
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.8), sharey=True,
                             constrained_layout=True)
    for ax, tag, title in ((axes[0], "K", "K valley"),
                           (axes[1], "Kp", r"K$'$ valley")):
        q = data[f"{tag}_q"]
        E = data[f"{tag}_E"]
        S = data[f"{tag}_S"]
        Pk = data[f"{tag}_Pkink"]
        wall = Pk > 0.3
        ax.scatter(q[~wall], E[~wall], s=1.2, color="0.75", alpha=0.5,
                   linewidths=0, rasterized=True, zorder=1,
                   label="edge / bulk")
        loc = np.clip((Pk[wall] - 0.3) / 0.4, 0, 1)
        sc = ax.scatter(q[wall], E[wall], c=S[wall], s=4 + 26 * loc,
                        cmap="RdBu_r", vmin=-1, vmax=1, linewidths=0.15,
                        edgecolors="0.35", rasterized=True, zorder=3)
        ax.axhline(0, color="0.6", lw=0.6)
        ax.axhline(VMIN, color="0.4", lw=0.7, ls="--")
        ax.axhline(CMAX, color="0.4", lw=0.7, ls="--")
        ax.axvline(0, color="0.75", lw=0.6, ls=":")
        ax.set_xlim(-0.4, 0.4)
        ax.set_ylim(-0.20, 0.20)
        ax.set_xlabel(r"$q$ (nm$^{-1}$)")
        ax.set_title(title)
    axes[0].set_ylabel("E (eV)")
    axes[0].legend(loc="upper left", fontsize=7.5, frameon=False)
    fig.colorbar(sc, ax=axes, fraction=0.03, pad=0.02,
                 label=r"$\langle s_z \rangle$")
    fig.suptitle(
        r"Interlayer-potential kink-antikink (true gap 0.2 eV, dashed) "
        r"with edge mass $m$=-3 eV (1 nm): W=8 nm, w=1 nm, "
        r"$\Delta_Z$=14.4 meV, $\lambda_{SV}$=10 meV, 200 chains",
        fontsize=9.3,
    )
    fig.savefig(HERE / "interlayer_kink_clean_dispersion.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print("saved interlayer_kink_clean_dispersion.png")
    print(f"done in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
