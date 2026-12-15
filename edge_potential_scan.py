"""
Shift the armchair edge states with a local edge potential.

The open 100-chain ribbon has two armchair edges, which host the four
nearly flat bands near E ~ 0.04-0.13 eV.  A local onsite potential on
the outermost 1 nm of each edge shifts those states in energy without
moving the kink states (which sit at the ribbon centre).

This script scans the edge potential V_edge at K and colours each state
by P_edge - P_kink (blue = edge, red = kink).

Outputs:
  blg_ribbon_edge_shift.png
  blg_ribbon_edge_shift_data.npz
"""

import pathlib

import numpy as np
import pybinding as pb

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import blg_ribbon_model as blg

HERE = pathlib.Path(__file__).resolve().parent

N_CHAINS = 100
DELTA0 = 0.10
WALL_WIDTH = 0.15
EDGE_WIDTH = 1.0
V_VALUES = np.round(np.arange(-0.10, 0.3001, 0.05), 2)


def main():
    model0, _ = blg.build_model(n_chains=N_CHAINS)
    ymin, ymax = model0.system.y.min(), model0.system.y.max()
    y0 = 0.5 * (ymin + ymax)
    k_center = 2.0 * np.pi / (3.0 * blg.A)

    rows = []
    for V in V_VALUES:
        lat = blg.build_lattice()
        shape = pb.primitive(1, N_CHAINS)
        sym = pb.translational_symmetry(a1=True, a2=False)

        @pb.onsite_energy_modifier
        def mass(energy, y, sub_id):
            name = str(sub_id)
            delta = DELTA0 * np.tanh((y - y0) / WALL_WIDTH)
            if name.startswith("A"):
                energy -= delta / 2.0
            elif name.startswith("B"):
                energy += delta / 2.0
            return energy

        @pb.onsite_energy_modifier
        def edge_pot(energy, y):
            return energy + V * (
                (y < ymin + EDGE_WIDTH) | (y > ymax - EDGE_WIDTH)
            )

        model = pb.Model(lat, shape, sym, mass, edge_pot)
        names, y, layer, up = blg.site_data(model, lat)
        kink = np.abs(y - y0) < 2.0
        edge = (y < ymin + 2.0) | (y > ymax - 2.0)

        model.set_wave_vector([k_center, 0.0])
        E = model.hamiltonian  # force build
        solver = blg.make_solver(model)
        solver.set_wave_vector([k_center, 0.0])
        energies = solver.eigenvalues
        vecs = solver.eigenvectors
        for i in range(len(energies)):
            if abs(energies[i]) > 0.45:
                continue
            p = np.abs(vecs[:, i]) ** 2
            pe = p[edge].sum()
            pk = p[kink].sum()
            if pe < 0.15 and pk < 0.15:
                continue
            rows.append((V, energies[i], pk - pe, pe, pk))
        print(f"V_edge={V:+.2f} eV: done")

    arr = np.array(rows)
    np.savez(
        HERE / "blg_ribbon_edge_shift_data.npz",
        V=arr[:, 0], E=arr[:, 1], diff=arr[:, 2],
        P_edge=arr[:, 3], P_kink=arr[:, 4],
        delta0=DELTA0, n_chains=N_CHAINS,
    )

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "figure.dpi": 120,
            "savefig.dpi": 300,
        }
    )
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    sc = ax.scatter(
        arr[:, 0], arr[:, 1], c=arr[:, 2], cmap="RdBu_r",
        vmin=-0.3, vmax=0.3, s=28, linewidths=0.3, edgecolors="0.3",
    )
    ax.axhline(0.0, color="0.6", lw=0.6)
    ax.set_xlabel(r"edge potential $V_{\rm edge}$ (eV)")
    ax.set_ylabel("E at K (eV)")
    ax.set_title(
        rf"Edge-state tuning, $\Delta_0$={DELTA0:.2f} eV, "
        f"outer {EDGE_WIDTH:.1f} nm"
    )

    handles = [
        plt.Line2D([], [], marker="o", ls="", markerfacecolor="tab:blue",
                   markeredgecolor="0.3", markersize=7,
                   label="edge-localized"),
        plt.Line2D([], [], marker="o", ls="", markerfacecolor="tab:red",
                   markeredgecolor="0.3", markersize=7,
                   label="kink-localized"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=8)

    cbar = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label(r"$P_{\rm kink}-P_{\rm edge}$")

    fig.text(
        0.5, 0.01,
        f"{N_CHAINS} chains; the edge potential moves the four flat "
        "armchair bands while leaving the kink levels nearly fixed",
        ha="center", fontsize=7.8,
    )
    fig.savefig(HERE / "blg_ribbon_edge_shift.png", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {HERE / 'blg_ribbon_edge_shift.png'}")


if __name__ == "__main__":
    main()
