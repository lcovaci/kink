"""
Cleaned dispersion figure from the saved final-configuration data.

Background (small-dot) states in layer_soc_exchange_final_dispersion.png
are NOT bulk states in the gap:
  * armchair-edge states (P_edge > 0.3, P_wall ~ 0): they disperse
    linearly across the gap and account for all non-wall states with
    |E| < 0.1 eV;
  * bulk continuum states only enter near the window edges
    |E| >= 0.18-0.2 eV (the 2D bulk gap for uniform Delta = +-0.4 eV
    is ~0.18-0.24 eV).

Here the wall states (P_wall > 0.3) are drawn coloured by <s_z> and
sized by wall weight, while edge/bulk states are shown as faint gray
dots for context.

Output: layer_soc_exchange_final_dispersion_clean.png
"""

import pathlib

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent


def main():
    d = np.load(HERE / "layer_soc_exchange_final_dispersion_data.npz")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.8), sharey=True,
                             constrained_layout=True)
    for ax, tag, title in ((axes[0], "K", "K valley"),
                           (axes[1], "Kp", r"K$'$ valley")):
        q = d[f"{tag}_q"]
        E = d[f"{tag}_E"]
        S = d[f"{tag}_S"]
        Pk = d[f"{tag}_Pkink"]
        wall = Pk > 0.3
        ax.scatter(q[~wall], E[~wall], s=1.2, color="0.75", alpha=0.5,
                   linewidths=0, rasterized=True, zorder=1,
                   label="edge / bulk")
        loc = np.clip((Pk[wall] - 0.4) / 0.5, 0, 1)
        sc = ax.scatter(q[wall], E[wall], c=S[wall],
                        s=4 + 26 * loc, cmap="RdBu_r", vmin=-1, vmax=1,
                        linewidths=0.15, edgecolors="0.35", rasterized=True,
                        zorder=3)
        ax.axhline(0, color="0.6", lw=0.6)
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
        r"Wall states only (colored, sized by wall weight); "
        r"gray = armchair-edge / bulk-continuum states"
        "\n" r"d0.4 W6 w0.5: top $\Delta_Z$=11.32 meV, "
        r"bottom $\lambda_{SV}$=10 meV, 200 chains",
        fontsize=9.5,
    )
    fig.savefig(HERE / "layer_soc_exchange_final_dispersion_clean.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved layer_soc_exchange_final_dispersion_clean.png")


if __name__ == "__main__":
    main()
