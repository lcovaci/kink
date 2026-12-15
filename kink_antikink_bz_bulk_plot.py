"""
Full Brillouin-zone kink-antikink spectra for W = 3.0 and 4.0 nm, with the
two-dimensional bulk band structure of the same Hamiltonian overlaid.

Each figure has the same style as blg_ribbon_kink_antikink_bz_spin.png:
ribbon bulk states are faint gray dots, wall-localized states are colored
by the <s_z> of the lower-energy member of each spin pair, and the bulk
projection of the 2D crystal (same 8-band Hamiltonian, uniform mass
Delta0) is shaded in gray behind them.  A separate figure shows the bulk
band structure along Gamma-K-M-Gamma.

Parameters: Delta0 = 0.1 eV, wall width w = 0.15 nm, two-strip
interface mask of half-width 0.8 nm, interface weight P > 0.5.

The bulk projection is computed by sampling the transverse momentum ky
over one period at every ribbon kx and taking the envelope of the eight
bulk bands.  The ribbon's transverse modes sample discrete ky values, so
its states lie inside this projected continuum unless they are truly
bound; comparing the two separates bulk from wall-localized physics.

Outputs:
  blg_ribbon_kink_antikink_bz_spin_W3.0.png
  blg_ribbon_kink_antikink_bz_spin_W3.0_data.npz
  blg_ribbon_kink_antikink_bz_spin_W4.0.png
  blg_ribbon_kink_antikink_bz_spin_W4.0_data.npz
  blg_ribbon_bulk_bands.png
  blg_ribbon_bulk_bands_data.npz
"""

import pathlib
import time

import numpy as np
import pybinding as pb

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import blg_ribbon_model as blg

HERE = pathlib.Path(__file__).resolve().parent

DELTA0 = 0.10          # eV
WALL_WIDTH = 0.15      # nm
INTERFACE_HALF = 0.8   # nm, strip half-width around each wall
W_WALL_MIN = 0.35      # minimum weight inside the two wall strips
EDGE_GUARD = 0.10      # wall weight must exceed edge weight by this much
E_MAX = 0.75           # eV, window around the gap
N_K = 241              # points over the full ribbon Brillouin zone
N_KY = 161             # transverse-momentum samples for the bulk projection
W_VALUES = (3.0, 4.0)  # nm

B2 = 4.0 * np.pi / (np.sqrt(3.0) * blg.A)
SELECTION_TAG = f"wall>={W_WALL_MIN},edge>={EDGE_GUARD},E<={E_MAX}"


def style():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "legend.fontsize": 8.5,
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


def bulk_model(delta0=DELTA0, sign=+1):
    """2D bulk crystal with the same lattice, hoppings and SOC, uniform mass."""
    lat = blg.build_lattice()

    @pb.onsite_energy_modifier
    def mass(energy, y, sub_id):
        name = str(sub_id)
        # Eq. S1: A sites -Delta/2, B sites +Delta/2.
        if name.startswith("A"):
            energy -= sign * delta0 / 2.0
        elif name.startswith("B"):
            energy += sign * delta0 / 2.0
        return energy

    return pb.Model(lat, pb.translational_symmetry(), mass), lat


def bulk_projection(ks, delta0=DELTA0, n_ky=N_KY):
    """Envelope of the 8 bulk bands over ky, at every ribbon kx."""
    model, _ = bulk_model(delta0, +1)
    solver = blg.make_solver(model)
    kys = np.linspace(-B2 / 2.0, B2 / 2.0, n_ky)
    n_bands = model.system.num_sites
    lo = np.empty((len(ks), n_bands))
    hi = np.empty_like(lo)
    for i, kx in enumerate(ks):
        bands = np.empty((n_ky, n_bands))
        for j, ky in enumerate(kys):
            solver.set_wave_vector([kx, ky])
            bands[j] = np.sort(solver.eigenvalues)
        lo[i] = bands.min(axis=0)
        hi[i] = bands.max(axis=0)
    return lo, hi, kys


def scan_ribbon(model, interface, edge, up, ks):
    solver = blg.make_solver(model)
    down = ~up
    energies = np.empty((len(ks), model.system.num_sites))
    weights = np.empty_like(energies)
    spins = np.empty_like(energies)
    k_low, e_low, s_low = [], [], []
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
    return (
        energies,
        weights,
        spins,
        np.concatenate(k_low),
        np.concatenate(e_low),
        np.concatenate(s_low),
    )


def plot_ribbon_with_bulk(
    W, ks, energies, weights, k_low, e_low, s_low, lo, hi, n_sites
):
    style()
    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    x = np.broadcast_to(ks[:, None], energies.shape)
    bulk = weights < W_WALL_MIN

    # Projected 2D bulk continuum behind everything: everything below the
    # valence-band maximum and above the conduction-band minimum is bulk.
    ax.fill_between(
        ks, -0.75, hi[:, 3], color="0.55", alpha=0.16, lw=0, zorder=0
    )
    ax.fill_between(
        ks, lo[:, 4], 0.75, color="0.55", alpha=0.16, lw=0, zorder=0
    )
    ax.scatter(
        x[bulk], energies[bulk],
        s=0.7, c="0.72", alpha=0.35, linewidths=0,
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
        f"Kink-antikink, W = {W:.1f} nm: interface states colored by <s_z>"
    )

    handles = [
        Patch(facecolor="0.55", alpha=0.30, label="bulk projection"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="0.72",
               markeredgecolor="none", markersize=5, label="ribbon bulk"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="0.35",
               markeredgecolor="none", markersize=5,
               label="wall-localized (lower member)"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=False)

    cbar = fig.colorbar(
        sc, ax=ax, fraction=0.046, pad=0.03, ticks=[-1, -0.5, 0, 0.5, 1]
    )
    cbar.set_label("<s_z>")
    cbar.ax.set_yticklabels([r"$-1$", r"$-0.5$", r"$0$", r"$0.5$", r"$1$"])

    fig.text(
        0.5, 0.015,
        f"$\\Delta_0$={DELTA0:.2f} eV, $W$={W:.1f} nm, "
        f"$w$={WALL_WIDTH:.2f} nm; 30 zigzag chains; "
        f"bulk projection: uniform $\\pm\\Delta_0$, same Hamiltonian; "
        f"wall strips $\\pm${INTERFACE_HALF:.1f} nm, weight "
        f"$\\geq${W_WALL_MIN:.2f} and above edge weight",
        ha="center", fontsize=7.8,
    )
    path = HERE / f"blg_ribbon_kink_antikink_bz_spin_W{W:.1f}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def plot_bulk_bands(delta0=DELTA0, n_pts=121):
    """Bulk band structure along Gamma-K-M-Gamma with the same Hamiltonian."""
    model, _ = bulk_model(delta0, +1)
    solver = blg.make_solver(model)

    gamma = np.array([0.0, 0.0])
    # K is the valley projected onto the ribbon's +k axis, consistent with
    # the ribbon figures (kx = +2*pi/(3A)); K' is the other corner.
    kpt = np.array([2.0 * np.pi / (3.0 * blg.A), B2 / 2.0])
    kp_pt = np.array([4.0 * np.pi / (3.0 * blg.A), 0.0])
    mpt = 0.5 * (kpt + kp_pt)
    corners = np.array([gamma, kpt, mpt, gamma])
    labels = [r"$\Gamma$", "K", "M", r"$\Gamma$"]

    path = np.vstack(
        [np.linspace(a, b, n_pts, endpoint=False)
         for a, b in zip(corners[:-1], corners[1:])]
        + [corners[-1][None, :]]
    )
    dist = np.concatenate(
        ([0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
    )

    energies = np.empty((len(path), model.system.num_sites))
    for i, k in enumerate(path):
        solver.set_wave_vector(k)
        energies[i] = solver.eigenvalues

    np.savez(
        HERE / "blg_ribbon_bulk_bands_data.npz",
        path=path,
        distance=dist,
        energies=energies,
        corners=corners,
        delta0=delta0,
    )

    style()
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    for n in range(energies.shape[1]):
        ax.plot(dist, energies[:, n], color="0.15", lw=0.9)
    for x in dist[[0, n_pts, 2 * n_pts, 3 * n_pts]]:
        ax.axvline(x, color="0.6", lw=0.6, ls=":")

    ticks = dist[[0, n_pts, 2 * n_pts, 3 * n_pts]]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_xlim(dist[0], dist[-1])
    ax.set_ylim(-4.0, 4.0)
    ax.set_ylabel("E (eV)")
    ax.set_title(
        f"Bulk BLG, same Hamiltonian: $\\Delta_0$={delta0:.2f} eV"
    )
    ax.axhline(0.0, color="0.6", lw=0.6)

    # Bulk gap at K.
    k_index = n_pts
    e_k = np.sort(energies[k_index])
    gap = e_k[4] - e_k[3]

    # Zoom on the K point, where the proximity-induced gap opens.
    axins = ax.inset_axes([0.58, 0.54, 0.37, 0.34])
    for n in range(energies.shape[1]):
        axins.plot(dist, energies[:, n], color="0.15", lw=0.9)
    axins.set_xlim(ticks[1] - 0.6, ticks[1] + 0.6)
    axins.set_ylim(-0.6, 0.6)
    axins.axhline(0.0, color="0.7", lw=0.5)
    axins.axvline(ticks[1], color="0.7", lw=0.5, ls=":")
    axins.tick_params(labelsize=7)
    axins.set_title(f"zoom near K: gap {gap*1e3:.0f} meV", fontsize=8)

    fig.text(
        0.5, 0.015,
        f"uniform $\\pm\\Delta_0$; same $\\gamma$'s, $\\Delta_d$, U, "
        f"$\\lambda_{{\\rm int}}$, $\\lambda_{{\\rm sv}}$, $\\lambda_R$; "
        f"$\\Delta\\to-\\Delta$ changes E by < 0.2 meV",
        ha="center", fontsize=7.8,
    )
    path_png = HERE / "blg_ribbon_bulk_bands.png"
    fig.savefig(path_png, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path_png}")


def main():
    t0 = time.time()
    model0, _ = blg.build_model(n_chains=blg.N_CHAINS)
    y_center = 0.5 * (model0.system.y.min() + model0.system.y.max())
    ks = np.linspace(-np.pi / blg.A, np.pi / blg.A, N_K)

    proj_path = HERE / "blg_ribbon_bulk_projection.npz"
    lo = hi = kys = None
    if proj_path.exists():
        d = np.load(proj_path)
        if float(d["delta0"]) == DELTA0 and len(d["ks"]) == N_K:
            ks, lo, hi, kys = d["ks"], d["E_min"], d["E_max"], d["kys"]
            print("loaded cached bulk projection")
    if lo is None:
        lo, hi, kys = bulk_projection(ks)
        print(f"bulk projection: {len(ks)} kx x {len(kys)} ky, "
              f"{time.time() - t0:.1f} s")
        np.savez(
            proj_path,
            ks=ks, kys=kys, E_min=lo, E_max=hi, delta0=DELTA0,
        )

    for W in W_VALUES:
        tw = time.time()
        data_path = (
            HERE / f"blg_ribbon_kink_antikink_bz_spin_W{W:.1f}_data.npz"
        )
        if data_path.exists():
            d = np.load(data_path)
            if (
                float(d["delta0"]) == DELTA0
                and float(d["W_domain"]) == W
                and float(d["wall_width"]) == WALL_WIDTH
                and len(d["ks"]) == N_K
                and str(d["selection"]) == SELECTION_TAG
            ):
                print(f"W={W:.1f}: loaded cached ribbon scan")
                plot_ribbon_with_bulk(
                    W, ks, d["energies"], d["weights"],
                    d["k_lower_member"], d["E_lower_member"],
                    d["S_lower_member"], lo, hi, lo.shape[1],
                )
                continue

        wall_centers = (y_center - W / 2.0, y_center + W / 2.0)
        model, lat = blg.build_model(
            mass_profile=blg.kink_antikink(
                DELTA0, W, wall_width=WALL_WIDTH, y0=y_center
            )
        )
        names, y, layer, up = blg.site_data(model, lat)
        interface = blg.interface_mask(y, wall_centers, INTERFACE_HALF)
        edge = (y < y.min() + 0.9) | (y > y.max() - 0.9)

        energies, weights, spins, k_low, e_low, s_low = scan_ribbon(
            model, interface, edge, up, ks
        )
        np.savez(
            HERE / f"blg_ribbon_kink_antikink_bz_spin_W{W:.1f}_data.npz",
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
            W_domain=W,
            wall_width=WALL_WIDTH,
            bulk_E_min=lo,
            bulk_E_max=hi,
            selection=SELECTION_TAG,
        )
        print(f"W={W:.1f}: {len(k_low)} interface points, "
              f"{time.time() - tw:.1f} s")
        plot_ribbon_with_bulk(
            W, ks, energies, weights, k_low, e_low, s_low,
            lo, hi, lo.shape[1],
        )

    plot_bulk_bands()
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
