"""
Study 2: kink-antikink ribbon, sweep of Delta0 and wall separation W.

Mass profile (two sign changes, central +Delta0 domain of width W):

    Delta(y) = Delta0 * [ tanh((y-y0+W/2)/w)
                          - tanh((y-y0-W/2)/w) - 1 ]

with w = 0.15 nm and y0 at the centre of the ribbon.  Far from the
central domain Delta = -Delta0; inside it Delta = +Delta0.  This wall
width is wider than the 0.05 nm used in the original single-kink
demonstration; it avoids lattice-commensurability oscillations as the
two walls move across discrete zigzag chains (single-kink energies are
unchanged at the few-meV level).

Mass term: Eq. S1, i.e. -Delta/2 on A and +Delta/2 on B.  At each
(Delta0, W) and at both K and K', the wall-localized states form up to
four levels (two walls x two interface bands), each a nearly degenerate
spin pair.  Candidate states must pass an interface-weight threshold and
beat the ribbon edge weight, which rejects the edge states near E = 0.
We report:

  gap        E_pos_inner - E_neg_inner  (energy difference across E=0)
  split_*    separation of the outer/inner level of the same sign
  |S|        mean |<s_z>| of the two inner levels
  S_low      signed <s_z> of the lower member of the negative inner level
  v_F        mean |dE/dk| of the two inner levels at the valley (m/s)

The signed S_low of the negative inner level is what the spin panel and
the middle heatmap display; its sign change is the spin-character swap
discussed in the README.

Outputs in this folder:
  kink_antikink_sweep.csv
  kink_antikink_data.npz
  kink_antikink_summary.png
  kink_antikink_heatmaps.png
"""

import csv
import pathlib
import sys
import time

import numpy as np

import matplotlib
from matplotlib.patches import Patch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import blg_ribbon_model as blg  # noqa: E402

K_CENTER = 2.0 * np.pi / (3.0 * blg.A)
WALL_WIDTH = 0.15
DELTA0_VALUES = np.round(np.arange(0.35, 0.9001, 0.05), 2)
W_VALUES = np.round(np.arange(1.2, 3.0001, 0.2), 2)

E_MAX = 0.75        # eV
P_MIN = 0.45        # interface-weight threshold (strip mask)
STRIP_HALF = 0.8    # nm, half-width around each wall

# Centre the two walls inside the ribbon.
_model0, _ = blg.build_model(n_chains=blg.N_CHAINS)
Y_CENTER = 0.5 * (_model0.system.y.min() + _model0.system.y.max())


def style():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "legend.fontsize": 8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "figure.dpi": 120,
            "savefig.dpi": 300,
        }
    )


def classify_levels(levels, valley):
    """Split levels into inner/outer negative and positive ones."""
    negs = sorted([lev for lev in levels if lev["E"] < 0.0],
                  key=lambda lev: lev["E"])
    poss = sorted([lev for lev in levels if lev["E"] > 0.0],
                  key=lambda lev: lev["E"])
    if not negs or not poss:
        raise RuntimeError(f"missing interface level at {valley}: {levels}")
    out = dict(
        neg_outer=negs[0],
        neg_inner=negs[-1],
        pos_inner=poss[0],
        pos_outer=poss[-1],
        n_neg=len(negs),
        n_pos=len(poss),
    )
    out["split_neg"] = (
        (negs[-1]["E"] - negs[0]["E"]) * 1e3 if len(negs) >= 2 else np.nan
    )
    out["split_pos"] = (
        (poss[-1]["E"] - poss[0]["E"]) * 1e3 if len(poss) >= 2 else np.nan
    )
    return out


def member_spin_split_uev(res, level):
    """Energy splitting between the two spin partners of a level (ueV)."""
    e = res["states"]["E"][level["indices"]]
    return float((e.max() - e.min()) * 1e6)


def main():
    t0 = time.time()
    rows = []
    nD, nW = len(DELTA0_VALUES), len(W_VALUES)

    def grid():
        return np.full((nD, nW), np.nan)

    grids = {
        key: grid()
        for key in (
            "gap",
            "gap_kp",
            "S_inner",
            "S_inner_kp",
            "S_signed",
            "S_signed_kp",
            "S_neg_low",
            "S_neg_low_kp",
            "S_pos_low",
            "S_pos_low_kp",
            "v_inner",
            "v_inner_kp",
            "split_neg",
            "split_pos",
            "E_neg_outer",
            "E_neg_inner",
            "E_pos_inner",
            "E_pos_outer",
        )
    }

    for iD, delta0 in enumerate(DELTA0_VALUES):
        for iW, width in enumerate(W_VALUES):
            profile = blg.kink_antikink(
                delta0, width, WALL_WIDTH, y0=Y_CENTER
            )
            model, lat = blg.build_model(mass_profile=profile)
            centers = [Y_CENTER - width / 2.0, Y_CENTER + width / 2.0]
            _, y, _, _ = blg.site_data(model, lat)
            edge = (y < y.min() + 0.9) | (y > y.max() - 0.9)

            for valley, k0 in (("K", K_CENTER), ("K'", -K_CENTER)):
                res = blg.analyze_valley(
                    model,
                    lat,
                    k0,
                    centers,
                    half_width=STRIP_HALF,
                    e_max=E_MAX,
                    p_min=P_MIN,
                    n_states=32,
                    edge_mask=edge,
                    edge_guard=0.15,
                )
                c = classify_levels(res["levels"], valley)
                ni, pi = c["neg_inner"], c["pos_inner"]
                no, po = c["neg_outer"], c["pos_outer"]

                gap = (pi["E"] - ni["E"]) * 1e3
                s_inner = 0.5 * (ni["S_abs"] + pi["S_abs"])
                s_signed = 0.5 * (ni["S_low"] + pi["S_low"])
                v_inner = 0.5 * (abs(ni["v"]) + abs(pi["v"]))

                rows.append(
                    dict(
                        delta0=float(delta0),
                        W_nm=float(width),
                        valley=valley,
                        n_levels=len(res["levels"]),
                        E_neg_outer_meV=no["E"] * 1e3,
                        E_neg_inner_meV=ni["E"] * 1e3,
                        E_pos_inner_meV=pi["E"] * 1e3,
                        E_pos_outer_meV=po["E"] * 1e3,
                        gap_meV=gap,
                        split_neg_meV=c["split_neg"],
                        split_pos_meV=c["split_pos"],
                        S_neg_outer=no["S_abs"],
                        S_neg_inner=ni["S_abs"],
                        S_pos_inner=pi["S_abs"],
                        S_pos_outer=po["S_abs"],
                        S_neg_inner_low=ni["S_low"],
                        S_pos_inner_low=pi["S_low"],
                        S_inner_mean=s_inner,
                        S_inner_signed=s_signed,
                        spin_split_neg_ueV=member_spin_split_uev(res, ni),
                        spin_split_pos_ueV=member_spin_split_uev(res, pi),
                        P_neg_inner=ni["P"],
                        P_pos_inner=pi["P"],
                        v_neg_outer_m_s=no["v"],
                        v_neg_inner_m_s=ni["v"],
                        v_pos_inner_m_s=pi["v"],
                        v_pos_outer_m_s=po["v"],
                        v_inner_mag_m_s=v_inner,
                    )
                )

                suffix = "" if valley == "K" else "_kp"
                grids["gap" + suffix][iD, iW] = gap
                grids["S_inner" + suffix][iD, iW] = s_inner
                grids["S_signed" + suffix][iD, iW] = s_signed
                grids["S_neg_low" + suffix][iD, iW] = ni["S_low"]
                grids["S_pos_low" + suffix][iD, iW] = pi["S_low"]
                grids["v_inner" + suffix][iD, iW] = v_inner
                if valley == "K":
                    grids["split_neg"][iD, iW] = c["split_neg"]
                    grids["split_pos"][iD, iW] = c["split_pos"]
                    grids["E_neg_outer"][iD, iW] = no["E"] * 1e3
                    grids["E_neg_inner"][iD, iW] = ni["E"] * 1e3
                    grids["E_pos_inner"][iD, iW] = pi["E"] * 1e3
                    grids["E_pos_outer"][iD, iW] = po["E"] * 1e3

        print(
            f"Delta0={delta0:.2f} eV  "
            f"gap(W=1.2,2.0,3.0)="
            f"{grids['gap'][iD,0]:.0f},{grids['gap'][iD,(nW-1)//2]:.0f},"
            f"{grids['gap'][iD,-1]:.0f} meV  "
            f"S_inner(W=3.0)={grids['S_inner'][iD,-1]:.2f}  "
            f"v_inner(W=3.0)={grids['v_inner'][iD,-1]/1e5:.2f}e5 m/s"
        )

    # ---------------------------------------------------------------- data
    csv_path = HERE / "kink_antikink_sweep.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {csv_path}")

    np.savez(
        HERE / "kink_antikink_data.npz",
        delta0=DELTA0_VALUES,
        W_nm=W_VALUES,
        Y_CENTER=Y_CENTER,
        **grids,
    )
    print(f"saved {HERE / 'kink_antikink_data.npz'}")

    # ---------------------------------------------------------- line plots
    style()
    fig, axes = plt.subplots(
        2, 2, figsize=(11.8, 8.9),
        gridspec_kw={"wspace": 0.28, "hspace": 0.30},
    )
    ax_gap, ax_s, ax_v, ax_levels = axes.ravel()

    colors = plt.cm.viridis(np.linspace(0.0, 0.92, nD))

    for iD, delta0 in enumerate(DELTA0_VALUES):
        color = colors[iD]
        ax_gap.plot(
            W_VALUES, grids["gap"][iD], color=color, lw=1.3,
            marker="o", ms=3.5,
        )
        ax_gap.plot(
            W_VALUES, grids["gap_kp"][iD], color=color, lw=0,
            marker="o", ms=6.5, mfc="none",
        )
        ax_s.plot(
            W_VALUES, grids["S_neg_low"][iD], color=color, lw=1.3,
            marker="o", ms=3.5,
        )
        ax_s.plot(
            W_VALUES, grids["S_neg_low_kp"][iD], color=color, lw=0,
            marker="o", ms=6.5, mfc="none",
        )
        ax_v.plot(
            W_VALUES, grids["v_inner"][iD] / 1e6, color=color, lw=1.3,
            marker="o", ms=3.5,
        )
        ax_v.plot(
            W_VALUES, grids["v_inner_kp"][iD] / 1e6, color=color, lw=0,
            marker="o", ms=6.5, mfc="none",
        )

    ax_gap.set_xlabel("W (nm)")
    ax_gap.set_ylabel(r"$E_{\rm pos}-E_{\rm neg}$ (meV)")
    ax_gap.set_title("(a) inner interface-state gap")
    ax_s.set_xlabel("W (nm)")
    ax_s.set_ylabel(r"$S_{\rm low}$ of negative inner level")
    ax_s.set_ylim(-1.05, 1.05)
    ax_s.axhline(0.0, color="0.5", lw=0.6)
    ax_s.set_title("(b) spin of negative inner level")
    ax_v.set_xlabel("W (nm)")
    ax_v.set_ylabel(r"mean $|v_F|$ ($10^6$ m/s)")
    ax_v.set_title("(c) Fermi velocity of inner levels")

    # (d) Level energies for one representative Delta0.
    iD_rep = int(np.argmin(np.abs(DELTA0_VALUES - 0.50)))
    ax_levels.fill_between(
        W_VALUES,
        grids["E_neg_inner"][iD_rep],
        grids["E_pos_inner"][iD_rep],
        color="gold", alpha=0.14, lw=0,
    )
    for key, color, label in (
        ("E_neg_outer", "tab:blue", "outer negative"),
        ("E_neg_inner", "tab:cyan", "inner negative"),
        ("E_pos_inner", "tab:orange", "inner positive"),
        ("E_pos_outer", "tab:red", "outer positive"),
    ):
        ax_levels.plot(
            W_VALUES, grids[key][iD_rep], color=color, lw=1.5,
            marker="o", ms=4, label=label,
        )
    ax_levels.axhline(0.0, color="0.4", lw=0.6)
    ax_levels.set_xlabel("W (nm)")
    ax_levels.set_ylabel("E (meV)")
    ax_levels.set_title(
        f"(d) interface levels at $\\Delta_0$={DELTA0_VALUES[iD_rep]:.2f} eV"
    )
    handles, labels = ax_levels.get_legend_handles_labels()
    handles.append(Patch(facecolor="gold", alpha=0.20, edgecolor="none"))
    labels.append("inner gap")
    ax_levels.legend(
        handles, labels, loc="center right", frameon=False, fontsize=8
    )

    sm = plt.cm.ScalarMappable(
        cmap=plt.cm.viridis, norm=plt.Normalize(DELTA0_VALUES[0],
                                                DELTA0_VALUES[-1])
    )
    sm.set_array([])
    cax = fig.add_axes([0.915, 0.55, 0.013, 0.35])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label(r"$\Delta_0$ (eV)")

    fig.suptitle(
        "Kink-antikink interface states: $\\Delta_0$ and W sweep at K and K′",
        y=0.985, fontsize=14,
    )
    fig.text(
        0.5, 0.012,
        f"30 zigzag chains; filled markers/lines: K, open markers: K′; "
        f"inner levels: $S_{{\\rm low}}$ negative $=+0.15\\ldots+0.91$, "
        f"positive $=-0.49\\ldots+0.24$; "
        f"$\\Delta_0\\in[{DELTA0_VALUES[0]:.2f},{DELTA0_VALUES[-1]:.2f}]$ eV, "
        f"$W\\in[{W_VALUES[0]:.1f},{W_VALUES[-1]:.1f}]$ nm, "
        f"wall width {WALL_WIDTH:.2f} nm",
        ha="center", fontsize=8.2,
    )
    fig.savefig(HERE / "kink_antikink_summary.png", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {HERE / 'kink_antikink_summary.png'}")

    # ------------------------------------------------------------ heatmaps
    fig, axes = plt.subplots(
        1, 3, figsize=(16.4, 4.7), constrained_layout=True
    )
    heat = [
        (grids["gap"], "(a) inner gap (meV)", "cividis", None),
        (grids["S_neg_low"],
         "(b) signed $S_{\\rm low}$ of negative inner level", "RdBu_r", 1.0),
        (grids["v_inner"] / 1e6,
         "(c) inner-level $|v_F|$ ($10^6$ m/s)", "magma", None),
    ]
    for ax, (Z, title, cmap, vlim) in zip(axes, heat):
        kwargs = {} if vlim is None else dict(vmin=-vlim, vmax=vlim)
        pcm = ax.pcolormesh(
            W_VALUES, DELTA0_VALUES, Z, shading="gouraud", cmap=cmap,
            **kwargs,
        )
        levels = 5 if vlim is None else np.linspace(-vlim, vlim, 9)
        ax.contour(
            W_VALUES, DELTA0_VALUES, Z, levels=levels, colors="k",
            linewidths=0.4, alpha=0.30,
        )
        ax.set_xlabel("W (nm)")
        ax.set_ylabel(r"$\Delta_0$ (eV)")
        ax.set_title(title)
        fig.colorbar(pcm, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle(
        "Kink-antikink interface states: 2D dependence on $\\Delta_0$ and W",
        fontsize=13,
    )
    fig.savefig(HERE / "kink_antikink_heatmaps.png", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {HERE / 'kink_antikink_heatmaps.png'}")
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
