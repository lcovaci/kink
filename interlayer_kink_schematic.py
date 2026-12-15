"""
Schematic of the final interlayer-potential kink-antikink system with
magnetic exchange on the top layer and SOC on the bottom layer.

Panels:
 (a) device cross-section along the armchair width y: the two layers,
     the interlayer potential profile U(y) (+U0 central domain, -U0
     outer domains), the two domain walls, the armchair-edge staggered
     mass, and the layer-selective terms (top: exchange Delta_Z s_z;
     bottom: SOC lambda_SV, lambda_R).
 (b) lattice zoom across a domain wall: honeycomb lattice of the two
     layers, sublattices A/B, outer and central domains.
 (c) profiles U(y) and m(y): interlayer potential (U0=0.29 eV gives a
     true global gap of 0.20 eV) and edge mass (-3 eV in the outer 1 nm).
 (d) near-gap wall doublet levels at K and K': spin-split at K
     (23.6 meV) and degenerate at K' (0.001 meV).

Output: interlayer_kink_schematic.png
"""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle, FancyArrowPatch
from matplotlib.colors import TwoSlopeNorm

import blg_ribbon_model as blg
import interlayer_kink_model as ikm

HERE = pathlib.Path(__file__).resolve().parent

N_CHAINS = 200
U0 = 0.29
W = 8.0
WALL_W = 1.0
EDGE_MASS = -3.0
EDGE_WIDTH = 1.0
LSV = 10.0
LAM_R = 0.0
DZ = 14.40

RED, BLUE = "tab:red", "tab:blue"


def profile_U(y, y0):
    return U0 * (np.tanh((y - y0 + W / 2) / WALL_W)
                 - np.tanh((y - y0 - W / 2) / WALL_W) - 1.0)


def main():
    m0, _ = blg.build_model(n_chains=N_CHAINS)
    ymin, ymax = m0.system.y.min(), m0.system.y.max()
    y0 = 0.5 * (ymin + ymax)
    yw_l, yw_r = y0 - W / 2, y0 + W / 2

    fig = plt.figure(figsize=(13.6, 10.0))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 1.35, 1.0],
                          hspace=0.45, wspace=0.22,
                          left=0.07, right=0.98, top=0.93, bottom=0.07)

    # ================================================================ (a)
    ax = fig.add_subplot(gs[0, :])
    yy = np.linspace(ymin, ymax, 800)
    U = profile_U(yy, y0)
    # two horizontal strips: bottom layer (row 0) and top layer (row 1)
    for row, sign, label in ((0.0, -0.5, "bottom layer"),
                             (1.15, +0.5, "top layer")):
        vals = sign * U         # bottom: -U/2, top: +U/2
        ax.imshow(vals[None, :], aspect="auto", origin="lower",
                  extent=[ymin, ymax, row, row + 0.42],
                  cmap="RdBu_r", vmin=-U0, vmax=U0, alpha=0.85, zorder=1)
        ax.text(ymin - 0.8, row + 0.21, label, ha="right", va="center",
                fontsize=9, fontweight="bold")

    # edge mass strips
    for y_lo, y_hi in ((ymin, ymin + EDGE_WIDTH),
                       (ymax - EDGE_WIDTH, ymax)):
        for row in (0.0, 1.15):
            ax.add_patch(Rectangle((y_lo, row), y_hi - y_lo, 0.42,
                                   facecolor="none", edgecolor="0.2",
                                   hatch="////", lw=0.8, zorder=4))
    ax.text(ymin + 0.5, 1.70, "edge mass\n$m$=-3 eV\n(1 nm)", ha="center",
            va="bottom", fontsize=7.5, color="0.15")
    ax.text(ymax - 0.5, 1.70, "edge mass\n$m$=-3 eV\n(1 nm)", ha="center",
            va="bottom", fontsize=7.5, color="0.15")

    # walls
    for yw in (yw_l, yw_r):
        ax.axvline(yw, color="k", lw=1.2, ls="--", zorder=5)
    ax.annotate("", xy=(yw_r, 0.70), xytext=(yw_l, 0.70),
                arrowprops=dict(arrowstyle="<->", lw=1.1, color="k"))
    ax.text(y0, 0.76, r"$W$ = 8 nm", ha="center", va="bottom", fontsize=9)

    # domain labels
    ax.text(0.5 * (ymin + yw_l), 1.60, r"$U=-U_0$ (outer domain)",
            ha="center", fontsize=9, color=BLUE)
    ax.text(y0, 1.60, r"$U=+U_0$ (central domain)",
            ha="center", fontsize=9, color=RED)
    ax.text(0.5 * (yw_r + ymax), 1.60, r"$U=-U_0$ (outer domain)",
            ha="center", fontsize=9, color=BLUE)
    ax.text(yw_l - 0.3, -0.12, "wall\n$w$=1 nm", ha="right", va="top",
            fontsize=7.5)
    ax.text(yw_r + 0.3, -0.12, "wall", ha="left", va="top", fontsize=7.5)

    # layer-selective terms
    ax.annotate("", xy=(0.5 * (ymin + yw_l), 1.57),
                xytext=(0.5 * (ymin + yw_l), 1.25),
                arrowprops=dict(arrowstyle="->", lw=1.0, color="0.15"))
    ax.text(0.5 * (ymin + yw_l) + 0.4, 1.38,
            r"top: exchange $\Delta_Z s_z$ ($\Delta_Z$=14.4 meV)",
            fontsize=8.5, va="center")
    ax.annotate("", xy=(0.5 * (yw_r + ymax), 0.48),
                xytext=(0.5 * (yw_r + ymax), 0.80),
                arrowprops=dict(arrowstyle="->", lw=1.0, color="0.15"))
    ax.text(0.5 * (yw_r + ymax) - 0.4, 0.62,
            r"bottom: SOC $\lambda_{SV}$=10 meV",
            fontsize=8.5, ha="right", va="center")

    # periodic direction
    ax.annotate("", xy=(ymin + 4.0, -0.42), xytext=(ymin, -0.42),
                arrowprops=dict(arrowstyle="<->", lw=1.0, color="0.25"))
    ax.text(ymin + 2.0, -0.58, "periodic along zigzag (x)",
            ha="center", fontsize=8, color="0.25")
    ax.annotate("", xy=(ymax, -0.42), xytext=(ymax - 4.0, -0.42),
                arrowprops=dict(arrowstyle="<->", lw=1.0, color="0.25"))
    ax.text(ymax - 2.0, -0.58, "periodic", ha="center", fontsize=8,
            color="0.25")

    ax.set_xlim(ymin - 4.5, ymax + 3.5)
    ax.set_ylim(-0.75, 1.95)
    ax.set_yticks([])
    ax.set_xlabel("y (nm): armchair width (non-periodic)")
    ax.set_title(
        "(a) layer-selective interlayer-potential kink-antikink device "
        f"({N_CHAINS} chains = {ymax-ymin:.1f} nm)", fontsize=10.5)

    # ================================================================ (b)
    axb = fig.add_subplot(gs[1, 0])
    lat = blg.build_lattice()
    a1 = lat.vectors[0][:2]
    a2 = lat.vectors[1][:2]
    pos = {name: np.array(lat.sublattices[name].position[:2])
           for name in ("A1u", "B1u", "A2u", "B2u")}
    N_SHOW = 16
    NX = 10
    # center the patch on the left wall
    y_centers = np.array([0.5 * (pos["A1u"][1] + pos["B1u"][1])
                          + n2 * a2[1] for n2 in range(N_SHOW)])
    yshift = yw_l - 0.5 * (y_centers.min() + y_centers.max())
    xmax = NX * a1[0]

    # background shading by domain
    axb.axhspan(yshift - 0.8, yw_l - WALL_W / 2, color=BLUE, alpha=0.10,
                zorder=0)
    axb.axhspan(yw_l - WALL_W / 2, yw_l + WALL_W / 2, color="0.5",
                alpha=0.18, zorder=0)
    axb.axhspan(yw_l + WALL_W / 2, yshift + N_SHOW * a2[1], color=RED,
                alpha=0.10, zorder=0)

    top_names = ("A1u", "B1u")
    bot_names = ("A2u", "B2u")

    def layer_sites(names):
        out = []
        for nm in names:
            p = pos[nm]
            for n1 in range(NX):
                for n2 in range(N_SHOW):
                    x = p[0] + n1 * a1[0] + n2 * a2[0]
                    y = p[1] + n2 * a2[1] + yshift
                    out.append((nm, x, y))
        return out

    ts = layer_sites(top_names)
    bs = layer_sites(bot_names)
    axb.scatter([q[1] for q in bs], [q[2] for q in bs], s=15,
                facecolors="white", edgecolors=BLUE, lw=0.9, zorder=2)
    axb.scatter([q[1] for q in ts], [q[2] for q in ts], s=17,
                facecolors="tab:orange", edgecolors="k", lw=0.4, zorder=3)
    # mark A vs B shapes for the top layer
    for nm in top_names:
        sel = [(x, y) for (n, x, y) in ts if n == nm]
        mk = "o" if nm.startswith("A") else "s"
        axb.scatter([q[0] for q in sel], [q[1] for q in sel], s=17,
                    marker=mk, facecolors="tab:orange", edgecolors="k",
                    lw=0.4, zorder=3)
    axb.axhline(yw_l, color="k", lw=1.2, ls="--", zorder=4)
    bbox = dict(facecolor="white", alpha=0.75, edgecolor="none", pad=0.6)
    axb.text(0.03, yw_l + 0.10, r"wall", fontsize=7.5, bbox=bbox, zorder=5)
    axb.text(0.03, yw_l - 0.55, r"$-U_0$ outer", fontsize=7.5, color=BLUE,
             bbox=bbox, zorder=5)
    axb.text(0.03, yw_l + 0.32, r"$+U_0$ central", fontsize=7.5, color=RED,
             bbox=bbox, zorder=5)
    axb.set_xlim(-0.1, xmax + 0.1)
    axb.set_ylim(yw_l - N_SHOW * a2[1] / 2 - 0.1,
                 yw_l + N_SHOW * a2[1] / 2 + 0.1)
    axb.set_aspect("equal")
    axb.set_xlabel("x: zigzag direction (periodic)")
    axb.set_ylabel("y (nm)")
    axb.set_title("(b) lattice zoom across the left domain wall", fontsize=10)
    handles = [
        plt.Line2D([], [], marker="o", ls="", mfc="tab:orange", mec="k",
                   ms=6, label="top layer A (exchange)"),
        plt.Line2D([], [], marker="s", ls="", mfc="tab:orange", mec="k",
                   ms=6, label="top layer B"),
        plt.Line2D([], [], marker="o", ls="", mfc="white", mec=BLUE,
                   ms=6, label="bottom layer A (SOC)"),
        plt.Line2D([], [], marker="s", ls="", mfc="white", mec=BLUE,
                   ms=6, label="bottom layer B"),
    ]
    axb.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0),
               frameon=False, fontsize=7.2, labelspacing=0.35,
               handletextpad=0.3)

    # ================================================================ (c)
    axc = fig.add_subplot(gs[1, 1])
    axc.axhline(0, color="0.7", lw=0.6)
    axc.plot(yy, U, color="k", lw=1.8, label=r"interlayer potential $U(y)$")
    axc.fill_between(yy, 0, U, where=U > 0, color=RED, alpha=0.18)
    axc.fill_between(yy, 0, U, where=U < 0, color=BLUE, alpha=0.18)
    for y_lo, y_hi in ((ymin, ymin + EDGE_WIDTH),
                       (ymax - EDGE_WIDTH, ymax)):
        axc.axvspan(y_lo, y_hi, color="0.5", alpha=0.25)
        axc.text(0.5 * (y_lo + y_hi), 0.26, r"$m_{\rm edge}$",
                 ha="center", fontsize=8, rotation=90, va="top")
    for yw in (yw_l, yw_r):
        axc.axvline(yw, color="0.4", lw=0.8, ls=":")
    axc.set_xlim(ymin - 0.3, ymax + 0.3)
    axc.set_ylim(-0.40, 0.40)
    axc.set_xlabel("y (nm)")
    axc.set_ylabel(r"$U(y)$ (eV)")
    axc.set_title(
        r"(c) profiles: $U_0$=0.29 eV ($\pm U_0$), true gap 0.20 eV; "
        r"edge mass $m$=-3 eV", fontsize=9.5)
    axc.legend(fontsize=8, frameon=False, loc="upper right")
    axc.text(y0, 0.33, r"$+U_0$", ha="center", color=RED, fontsize=10)
    axc.text(0.5 * (ymin + yw_l), -0.33, r"$-U_0$", ha="center",
             color=BLUE, fontsize=10)
    axc.text(0.5 * (yw_r + ymax), -0.33, r"$-U_0$", ha="center",
             color=BLUE, fontsize=10)

    # ================================================================ (d)
    axd = fig.add_subplot(gs[2, :])
    vmin, vmax = -89.07, 111.24
    axd.axhspan(vmin, vmax, color="0.93", zorder=0)
    axd.axhline(vmin, color="0.45", lw=0.9, ls="--")
    axd.axhline(vmax, color="0.45", lw=0.9, ls="--")
    axd.text(-0.42, vmin - 7, "valence band max -89.1 meV", fontsize=8,
             color="0.35")
    axd.text(-0.42, vmax + 2, "conduction band min +111.2 meV", fontsize=8,
             color="0.35")

    # K levels
    eK_lo, eK_hi = -75.57, -51.98
    eKp = -63.35
    axd.plot([0.18, 0.42], [eK_lo, eK_lo], color=BLUE, lw=3.2,
             solid_capstyle="round")
    axd.plot([0.18, 0.42], [eK_hi, eK_hi], color=RED, lw=3.2,
             solid_capstyle="round")
    axd.text(0.43, eK_lo, r"$\downarrow$", color=BLUE, fontsize=15,
             va="center")
    axd.text(0.43, eK_hi, r"$\uparrow$", color=RED, fontsize=15,
             va="center")
    axd.annotate("", xy=(0.30, eK_hi), xytext=(0.30, eK_lo),
                 arrowprops=dict(arrowstyle="<->", lw=1.1, color="k"))
    axd.text(0.16, 0.5 * (eK_lo + eK_hi),
             r"$\Delta_s$ = 23.59 meV", ha="right", va="center", fontsize=9)
    axd.text(0.30, 120, "K valley", ha="center", fontsize=10,
             fontweight="bold")

    # K' levels (degenerate)
    axd.plot([0.65, 0.89], [eKp + 1.0, eKp + 1.0], color=RED, lw=3.2,
             solid_capstyle="round")
    axd.plot([0.65, 0.89], [eKp - 1.0, eKp - 1.0], color=BLUE, lw=3.2,
             solid_capstyle="round")
    axd.text(0.90, eKp + 1.0, r"$\uparrow$", color=RED, fontsize=15,
             va="center")
    axd.text(0.90, eKp - 1.0, r"$\downarrow$", color=BLUE, fontsize=15,
             va="center")
    axd.annotate("", xy=(0.77, eKp + 1.0), xytext=(0.77, eKp - 1.0),
                 arrowprops=dict(arrowstyle="<->", lw=1.1, color="k"))
    axd.text(0.62, eKp, r"$\Delta_s$ = 0.001 meV", ha="right", va="center",
             fontsize=9)
    axd.text(0.77, 120, "K$'$ valley", ha="center", fontsize=10,
             fontweight="bold")

    axd.set_xlim(-0.05, 1.0)
    axd.set_ylim(-110, 135)
    axd.set_xticks([])
    axd.set_ylabel("E (meV)")
    axd.set_title(
        "(d) near-gap wall doublet: valley-selective spin splitting "
        "(colour = spin, arrows = spin orientation)", fontsize=10)
    axd.text(0.5, -104,
             r"wall states inside the 0.2 eV gap (edge states removed by "
             r"the armchair edge mass)", ha="center", fontsize=8,
             color="0.35")

    fig.savefig(HERE / "interlayer_kink_schematic.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print("saved interlayer_kink_schematic.png")


if __name__ == "__main__":
    main()
