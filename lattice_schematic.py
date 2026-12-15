"""
Schematic of the ribbon lattice configuration used in the kink studies.

Panel (a): top view of the bilayer honeycomb ribbon.  The zigzag direction
is periodic (a1); the width is along the armchair direction (a2) and is
terminated by two armchair edges.  The mass kink sits in the middle of
the ribbon: Delta = -Delta0 on one side, +Delta0 on the other.  The outer
1 nm of each edge carries the edge potential V_edge.

Panel (b): the corresponding mass profile Delta(y) with the tanh kink and
the edge-potential regions.

Output:
  blg_ribbon_lattice_schematic.png
"""

import pathlib

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyArrowPatch

import blg_ribbon_model as blg

HERE = pathlib.Path(__file__).resolve().parent

N_SHOW = 16          # chains shown (the calculation uses 150)
NX = 10              # unit cells along the periodic direction
EDGE_W = 1.0         # nm
WALL_WIDTH = 0.15
DELTA0 = 0.10
V_EDGE = 0.40


def main():
    lat = blg.build_lattice()
    a1, a2 = lat.vectors[0][:2], lat.vectors[1][:2]
    H = a2[1]

    top = ("A1u", "B1u")
    bot = ("A2u", "B2u")
    pos = {name: np.array(lat.sublattices[name].position[:2])
           for name in top + bot}

    width = N_SHOW * H
    y0 = 0.5 * (pos["A1u"][1] + pos["A1u"][1] + (N_SHOW - 1) * H)
    ymin = min(pos[n][1] for n in top + bot)
    ymax = ymin + (N_SHOW - 1) * H

    fig = plt.figure(figsize=(13.0, 9.6))
    gs = fig.add_gridspec(
        2, 1, height_ratios=[2.5, 1.0], hspace=0.32,
        left=0.08, right=0.97, top=0.93, bottom=0.08,
    )
    ax = fig.add_subplot(gs[0])
    axp = fig.add_subplot(gs[1])

    # ---------------------------------------------------------------- (a)
    xmax = NX * a1[0]
    ax.axvspan(0, xmax, color="0.97", zorder=0)

    def sites_in_layer(names):
        out = []
        for name in names:
            base = pos[name]
            for n1 in range(NX):
                for n2 in range(N_SHOW):
                    x = base[0] + n1 * a1[0] + n2 * a2[0]
                    y = base[1] + n2 * a2[1]
                    out.append((name, x, y))
        return out

    top_sites = sites_in_layer(top)
    bot_sites = sites_in_layer(bot)

    # bonds (top and bottom layers)
    for group in (top_sites, bot_sites):
        for name, x, y in group:
            if name.startswith("A"):
                for name2, x2, y2 in group:
                    if name2.startswith("B") and abs(
                        np.hypot(x2 - x, y2 - y) - blg.A_CC
                    ) < 1e-3:
                        ax.plot([x, x2], [y, y2], color="0.72", lw=0.55,
                                zorder=1)

    for name, x, y in bot_sites:
        marker = "o" if name.startswith("A") else "s"
        ax.plot(x, y, marker=marker, ms=6.2, mfc="white",
                mec="tab:blue", mew=0.9, zorder=2)
    for name, x, y in top_sites:
        marker = "o" if name.startswith("A") else "s"
        ax.plot(x, y, marker=marker, ms=6.2, mfc="tab:orange",
                mec="k", mew=0.5, zorder=3)

    # mass domains
    ax.axhspan(ymin - 0.25, y0, color="tab:blue", alpha=0.08, zorder=0)
    ax.axhspan(y0, ymax + 0.25, color="tab:red", alpha=0.08, zorder=0)
    ax.axhline(y0, color="k", lw=1.4, ls="--", zorder=4)

    # edge regions
    for yy in (ymin, ymax):
        lo, hi = yy - EDGE_W / 2, yy + EDGE_W / 2
        ax.axhspan(lo, hi, color="0.5", alpha=0.16, zorder=0)
    ax.axhline(ymin + EDGE_W, color="0.45", lw=0.7, ls=":", zorder=4)
    ax.axhline(ymax - EDGE_W, color="0.45", lw=0.7, ls=":", zorder=4)

    ax.set_xlim(-0.15, xmax + 0.15)
    ax.set_ylim(ymin - 0.9, ymax + 0.9)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$: zigzag direction (periodic)")
    ax.set_ylabel(r"$y$: armchair width")

    bbox = dict(facecolor="white", alpha=0.80, edgecolor="none", pad=1.0)
    ax.text(0.55 * xmax, y0 + 0.14, r"kink $\Delta=0$", fontsize=9, bbox=bbox)
    ax.text(0.30, 0.72 * ymax, r"$+\Delta_0$", color="tab:red",
            fontsize=12, bbox=bbox)
    ax.text(0.30, 0.22 * ymax, r"$-\Delta_0$", color="tab:blue",
            fontsize=12, bbox=bbox)
    ax.text(0.04 * xmax, ymin + 0.5 * EDGE_W,
            r"$V_{\rm edge}$", fontsize=9, color="0.3", bbox=bbox)
    ax.text(0.04 * xmax, ymax - 0.5 * EDGE_W,
            r"$V_{\rm edge}$", fontsize=9, color="0.3", bbox=bbox)

    # periodic-direction arrows
    for yy in (ymin - 0.55, ymax + 0.55):
        ax.annotate(
            "", xy=(xmax - 0.05, yy), xytext=(0.05, yy),
            arrowprops=dict(arrowstyle="<->", lw=1.0, color="0.25"),
        )
    ax.text(xmax / 2, ymin - 0.85, "periodic boundary (zigzag)",
            ha="center", fontsize=8.5, color="0.25")

    handles = [
        plt.Line2D([], [], marker="o", ls="", mfc="tab:orange", mec="k",
                   ms=7, label="top layer, A"),
        plt.Line2D([], [], marker="s", ls="", mfc="tab:orange", mec="k",
                   ms=7, label="top layer, B"),
        plt.Line2D([], [], marker="o", ls="", mfc="white", mec="tab:blue",
                   ms=7, label="bottom layer, A"),
        plt.Line2D([], [], marker="s", ls="", mfc="white", mec="tab:blue",
                   ms=7, label="bottom layer, B"),
        Patch(facecolor="0.5", alpha=0.3, label=r"edge region (1 nm)"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0),
              frameon=False, fontsize=7.5, labelspacing=0.4,
              handletextpad=0.4)
    ax.set_title(
        f"(a) ribbon lattice: {N_SHOW} of {150} chains shown, "
        f"periodic along zigzag", fontsize=10,
    )

    # ---------------------------------------------------------------- (b)
    yy = np.linspace(ymin - 0.4, ymax + 0.4, 600)
    delta = DELTA0 * np.tanh((yy - y0) / WALL_WIDTH)
    axp.axhline(0, color="0.6", lw=0.6)
    axp.plot(yy, delta / DELTA0, color="k", lw=1.6)
    axp.fill_between(yy, 0, delta / DELTA0, where=delta > 0,
                     color="tab:red", alpha=0.18)
    axp.fill_between(yy, 0, delta / DELTA0, where=delta < 0,
                     color="tab:blue", alpha=0.18)
    for yy0 in (ymin, ymax):
        axp.axvspan(yy0 - EDGE_W / 2, yy0 + EDGE_W / 2,
                    color="0.5", alpha=0.18)
    axp.axvline(y0, color="k", lw=1.0, ls="--")
    axp.set_xlim(ymin - 0.4, ymax + 0.4)
    axp.set_ylim(-1.35, 1.35)
    axp.set_xlabel(r"$y$ (nm)")
    axp.set_ylabel(r"$\Delta(y)/\Delta_0$")
    axp.set_title(
        rf"(b) mass profile: $\Delta_0$={DELTA0:.2f} eV, "
        rf"$w$={WALL_WIDTH:.2f} nm; edge potential {V_EDGE:.1f} eV",
        fontsize=10,
    )
    axp.text(y0 + 0.35, 0.55, r"$\Delta_0\tanh(y/w)$", fontsize=9)
    axp.text(ymin + 0.05, -1.15, r"$V_{\rm edge}$", fontsize=9, color="0.3")
    axp.text(ymax - 0.75, -1.15, r"$V_{\rm edge}$", fontsize=9, color="0.3")

    fig.savefig(HERE / "blg_ribbon_lattice_schematic.png",
                bbox_inches="tight")
    plt.close(fig)
    print(f"saved {HERE / 'blg_ribbon_lattice_schematic.png'}")


if __name__ == "__main__":
    main()
