"""
Full Brillouin-zone band structure of the kink-antikink ribbon with the
interface states colored by their spin expectation <s_z>.

Same style as blg_ribbon_kink_bz_spin.png: bulk states are small gray
dots, interface states are colored on a diverging red/blue scale for
<s_z> in [-1, 1], and each interface level is represented by the
lower-energy member of its nearly degenerate spin pair.

Parameters: Delta0 = 0.1 eV, central domain width W = 2.0 nm, wall
width w = 0.15 nm.  These match the conventions of the kink-antikink
study (two interface strips of half-width 0.8 nm around the walls,
interface weight P > 0.50).  The model and eigensolver are the shared
ones in blg_ribbon_model.py (double precision).

Outputs:
  blg_ribbon_kink_antikink_bz_spin.png
  blg_ribbon_kink_antikink_bz_spin_data.npz
"""

import pathlib
import time

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import blg_ribbon_model as blg

HERE = pathlib.Path(__file__).resolve().parent

DELTA0 = 0.10          # eV
W_DOMAIN = 2.0         # nm, separation of the two domain walls
WALL_WIDTH = 0.15      # nm, same as the kink-antikink study
INTERFACE_HALF = 0.8   # nm, strip half-width around each wall
W_WALL_MIN = 0.35      # minimum weight inside the two wall strips
EDGE_GUARD = 0.10      # wall weight must exceed edge weight by this much
E_MAX = 0.75           # eV, window around the gap
N_K = 241              # points over the full Brillouin zone


def style():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "figure.dpi": 120,
            "savefig.dpi": 300,
        }
    )


def lower_member_indices(energies, w_wall, w_edge, tol=0.002):
    """Lower-energy member of each wall-localized level."""
    cand = np.where(
        (np.abs(energies) <= E_MAX)
        & (w_wall >= W_WALL_MIN)
        & (w_wall - w_edge >= EDGE_GUARD)
    )[0]
    if len(cand) == 0:
        return np.array([], dtype=int)
    cand = cand[np.argsort(energies[cand])]
    groups = []
    current = [cand[0]]
    for j in cand[1:]:
        if abs(energies[j] - energies[current[-1]]) <= tol:
            current.append(j)
        else:
            groups.append(current)
            current = [j]
    groups.append(current)
    return np.array(
        [min(group, key=lambda j: energies[j]) for group in groups],
        dtype=int,
    )


def main():
    t0 = time.time()
    model0, _ = blg.build_model(n_chains=blg.N_CHAINS)
    y_center = 0.5 * (model0.system.y.min() + model0.system.y.max())
    wall_centers = (y_center - W_DOMAIN / 2.0, y_center + W_DOMAIN / 2.0)

    model, lat = blg.build_model(
        mass_profile=blg.kink_antikink(
            DELTA0, W_DOMAIN, wall_width=WALL_WIDTH, y0=y_center
        )
    )
    names, y, layer, up = blg.site_data(model, lat)
    down = ~up
    interface = blg.interface_mask(y, wall_centers, INTERFACE_HALF)
    edge = (y < y.min() + 0.9) | (y > y.max() - 0.9)

    solver = blg.make_solver(model)
    ks = np.linspace(-np.pi / blg.A, np.pi / blg.A, N_K)
    energies = np.empty((N_K, model.system.num_sites))
    weights = np.empty_like(energies)
    spins = np.empty_like(energies)
    k_low = []
    e_low = []
    s_low = []

    for i, k in enumerate(ks):
        solver.set_wave_vector([k, 0.0])
        energies[i] = solver.eigenvalues
        vec = solver.eigenvectors
        weights[i] = np.sum(np.abs(vec[interface, :]) ** 2, axis=0)
        edge_w = np.sum(np.abs(vec[edge, :]) ** 2, axis=0)
        spins[i] = np.sum(np.abs(vec[up, :]) ** 2, axis=0) - np.sum(
            np.abs(vec[down, :]) ** 2, axis=0
        )
        chosen = lower_member_indices(energies[i], weights[i], edge_w)
        k_low.append(np.full(len(chosen), k))
        e_low.append(energies[i, chosen])
        s_low.append(spins[i, chosen])

    k_low = np.concatenate(k_low)
    e_low = np.concatenate(e_low)
    s_low = np.concatenate(s_low)

    np.savez(
        HERE / "blg_ribbon_kink_antikink_bz_spin_data.npz",
        ks=ks,
        energies=energies,
        weights=weights,
        spins=spins,
        interface_mask=interface,
        wall_centers=np.array(wall_centers),
        k_lower_member=k_low,
        E_lower_member=e_low,
        S_lower_member=s_low,
        delta0=DELTA0,
        W_domain=W_DOMAIN,
        wall_width=WALL_WIDTH,
    )
    print(f"scan: {N_K} k points, {model.system.num_sites} sites, "
          f"{time.time() - t0:.1f} s")
    print(f"interface lower-member points: {len(k_low)}")

    # ------------------------------------------------------------------ plot
    style()
    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    x = np.broadcast_to(ks[:, None], energies.shape)
    bulk = weights < W_WALL_MIN

    ax.scatter(
        x[bulk], energies[bulk],
        s=0.7, c="0.72", alpha=0.45, linewidths=0,
        rasterized=True, zorder=1,
    )
    sc = ax.scatter(
        k_low, e_low,
        s=6.5, c=s_low, cmap="RdBu_r",
        vmin=-1.0, vmax=1.0, alpha=0.95, linewidths=0,
        rasterized=True, zorder=3,
    )

    k_center = 2.0 * np.pi / (3.0 * blg.A)
    for sign in (-1, 1):
        ax.axvline(sign * k_center, color="tab:blue", ls="--", lw=0.8)
    ax.text(k_center + 0.15, 0.70, "K", color="tab:blue", fontsize=9)
    ax.text(-k_center + 0.15, 0.70, r"$K'$", color="tab:blue", fontsize=9)

    ax.set_xlim(-np.pi / blg.A, np.pi / blg.A)
    ax.set_ylim(-0.75, 0.75)
    ax.set_xlabel("k (1/nm)")
    ax.set_ylabel("E (eV)")
    ax.set_title(
        "Kink-antikink: interface states colored by <s_z>"
    )

    handles = [
        Line2D(
            [0], [0], marker="o", color="w", markerfacecolor="0.72",
            markeredgecolor="none", markersize=5, label="bulk",
        ),
        Line2D(
            [0], [0], marker="o", color="w", markerfacecolor="0.35",
            markeredgecolor="none", markersize=5,
            label="wall-localized (lower member)",
        ),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=False)

    cbar = fig.colorbar(
        sc, ax=ax, fraction=0.046, pad=0.03, ticks=[-1, -0.5, 0, 0.5, 1]
    )
    cbar.set_label("<s_z>")
    cbar.ax.set_yticklabels([r"$-1$", r"$-0.5$", r"$0$", r"$0.5$", r"$1$"])

    fig.text(
        0.5, 0.015,
        f"Kink-antikink: $\\Delta_0$={DELTA0:.2f} eV, "
        f"$W$={W_DOMAIN:.1f} nm, $w$={WALL_WIDTH:.2f} nm; "
        f"30 zigzag chains; wall strips $\\pm${INTERFACE_HALF:.1f} nm, "
        f"weight $\\geq${W_WALL_MIN:.2f} and above edge weight; "
        f"each level shown by its lower spin member",
        ha="center", fontsize=8.0,
    )
    fig.savefig(
        HERE / "blg_ribbon_kink_antikink_bz_spin.png", bbox_inches="tight"
    )
    plt.close(fig)
    print(f"saved {HERE / 'blg_ribbon_kink_antikink_bz_spin.png'}")
    print(f"saved {HERE / 'blg_ribbon_kink_antikink_bz_spin_data.npz'}")


if __name__ == "__main__":
    main()
