"""
Wide-ribbon kink and kink-antikink spectra at Delta0 = 0.1 eV.

Ribbon: 100 zigzag chains across the armchair width (~21.4 nm, 800 sites),
periodic along the zigzag direction.  The wide ribbon removes the
edge-state/wall-state hybridization that affected the 30-chain figures.

The spectrum is computed with a sparse shift-and-invert eigensolver
(scipy.sparse.linalg.eigsh, sigma = 0).  Only the states in a small
window around E = 0 are requested, which is much cheaper than a dense
diagonalization of the 800 x 800 Hamiltonian at every k.

Cases:
  (a) single kink, Delta(y) = Delta0 tanh(y/w), w = 0.15 nm
  (b) kink-antikink with wall separation W = 4.0 nm

Interface states are selected by their weight in the interface mask
relative to the uniform expectation for that mask (ratio >= 1.2) and
must exceed the weight in the outer 0.9 nm edge regions by 0.04.

Outputs:
  blg_ribbon_kink_wide_spin.png / _data.npz
  blg_ribbon_kink_antikink_W4.0_wide_spin.png / _data.npz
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

N_CHAINS = 100
DELTA0 = 0.10          # eV
WALL_WIDTH = 0.15      # nm
N_K = 241
E_MAX = 0.75           # eV, plotted window
RATIO_MIN = 1.20       # P / uniform mask weight
EDGE_GUARD = 0.04      # P_mask - P_edge
N_STATES = 96          # eigenpairs requested from shift-invert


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


def lower_members(energies, spins, cand, tol=0.002):
    """Lower-energy member of each group of nearby states."""
    cand = cand[np.argsort(energies[cand])]
    groups, current = [], [cand[0]]
    for j in cand[1:]:
        if abs(energies[j] - energies[current[-1]]) <= tol:
            current.append(j)
        else:
            groups.append(current)
            current = [j]
    groups.append(current)
    return np.array(
        [min(g, key=lambda j: energies[j]) for g in groups], dtype=int
    )


def scan_case(model, lat, centers, half_width, tag):
    path = HERE / f"{tag}_data.npz"
    if path.exists():
        d = np.load(path)
        if (
            float(d["delta0"]) == DELTA0
            and int(d["n_chains"]) == N_CHAINS
            and len(d["ks"]) == N_K
        ):
            print(f"{tag}: loaded cached scan")
            return (
                d["ks"], d["E_window"], d["P_window"],
                d["k_lower_member"], d["E_lower_member"],
                d["S_lower_member"],
            )

    names, y, layer, up = blg.site_data(model, lat)
    mask = blg.interface_mask(y, centers, half_width)
    edge = (y < y.min() + 0.9) | (y > y.max() - 0.9)
    mask_frac = float(mask.mean())

    solver = blg.make_window_solver(model, sigma=0.0, n_states=N_STATES)
    ks = np.linspace(-np.pi / blg.A, np.pi / blg.A, N_K)
    E_all = np.empty((N_K, N_STATES))
    P_all = np.empty_like(E_all)
    S_all = np.empty_like(E_all)
    k_low, e_low, s_low = [], [], []

    for i, k in enumerate(ks):
        solver.set_wave_vector([k, 0.0])
        E = solver.eigenvalues
        V = solver.eigenvectors
        P = np.sum(np.abs(V[mask, :]) ** 2, axis=0)
        Pe = np.sum(np.abs(V[edge, :]) ** 2, axis=0)
        S = np.sum(np.abs(V[up, :]) ** 2, axis=0) - np.sum(
            np.abs(V[~up, :]) ** 2, axis=0
        )
        E_all[i], P_all[i], S_all[i] = E, P, S

        cand = np.where(
            (np.abs(E) <= E_MAX)
            & (P >= RATIO_MIN * mask_frac)
            & (P - Pe >= EDGE_GUARD)
        )[0]
        if len(cand):
            chosen = lower_members(E, S, cand)
            k_low.append(np.full(len(chosen), k))
            e_low.append(E[chosen])
            s_low.append(S[chosen])

    k_low = np.concatenate(k_low) if k_low else np.array([])
    e_low = np.concatenate(e_low) if e_low else np.array([])
    s_low = np.concatenate(s_low) if s_low else np.array([])

    np.savez(
        HERE / f"{tag}_data.npz",
        ks=ks,
        E_window=E_all,
        P_window=P_all,
        S_window=S_all,
        k_lower_member=k_low,
        E_lower_member=e_low,
        S_lower_member=s_low,
        mask_fraction=mask_frac,
        delta0=DELTA0,
        n_chains=N_CHAINS,
    )
    print(f"{tag}: {len(k_low)} selected points, mask fraction "
          f"{mask_frac:.3f}")
    return ks, E_all, P_all, k_low, e_low, s_low


def plot_case(ks, E_all, k_low, e_low, s_low, title, caption, png,
              tag, emax=E_MAX, label="interface"):
    style()
    keep = np.abs(e_low) <= emax
    k_low, e_low, s_low = k_low[keep], e_low[keep], s_low[keep]
    fig, ax = plt.subplots(figsize=(9.8, 5.4))
    x = np.broadcast_to(ks[:, None], E_all.shape)
    win = np.abs(E_all) <= emax

    ax.scatter(
        x[win], E_all[win], s=0.8, c="0.72", alpha=0.35,
        linewidths=0, rasterized=True, zorder=1,
    )
    sc = ax.scatter(
        k_low, e_low, s=7.0, c=s_low, cmap="RdBu_r",
        vmin=-1.0, vmax=1.0, alpha=0.95, linewidths=0,
        rasterized=True, zorder=3,
    )

    k_center = 2.0 * np.pi / (3.0 * blg.A)
    for sign in (-1, 1):
        ax.axvline(sign * k_center, color="tab:blue", ls="--", lw=0.8)
    ax.text(k_center + 0.2, emax - 0.04 * emax, "K", color="tab:blue",
            fontsize=9)
    ax.text(-k_center + 0.2, emax - 0.04 * emax, r"$K'$",
            color="tab:blue", fontsize=9)

    ax.set_xlim(-np.pi / blg.A, np.pi / blg.A)
    ax.set_ylim(-emax, emax)
    ax.set_xlabel("k (1/nm)")
    ax.set_ylabel("E (eV)")
    ax.set_title(title)

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="0.72",
               markeredgecolor="none", markersize=5,
               label="other window states"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="0.35",
               markeredgecolor="none", markersize=5,
               label=f"{label} (lower member)"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=False)

    cbar = fig.colorbar(
        sc, ax=ax, fraction=0.046, pad=0.03, ticks=[-1, -0.5, 0, 0.5, 1]
    )
    cbar.set_label("<s_z>")
    cbar.ax.set_yticklabels([r"$-1$", r"$-0.5$", r"$0$", r"$0.5$", r"$1$"])

    fig.text(0.5, 0.015, caption, ha="center", fontsize=8.0)
    fig.savefig(HERE / png, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {HERE / png}")


def main():
    t0 = time.time()
    ks = np.linspace(-np.pi / blg.A, np.pi / blg.A, N_K)

    # (a) single kink
    model, lat = blg.build_model(
        n_chains=N_CHAINS,
        mass_profile=blg.single_kink(DELTA0, WALL_WIDTH),
    )
    data = scan_case(model, lat, [0.0], 1.0, "blg_ribbon_kink_wide_spin")
    plot_case(
        data[0], data[1], data[3], data[4], data[5],
        title=f"Single kink, {N_CHAINS} chains, "
              rf"$\Delta_0$={DELTA0:.2f} eV",
        caption=(
            f"Single kink, $w$={WALL_WIDTH:.2f} nm, {N_CHAINS} zigzag "
            rf"chains (21.4 nm); interface mask $|y|<1$ nm, "
            rf"$P \geq {RATIO_MIN:.1f}\times$ uniform, $P-P_{{\rm edge}}"
            rf" \geq {EDGE_GUARD:.2f}$; shift-invert window $|E|\leq"
            rf"0.25$ eV"
        ),
        png="blg_ribbon_kink_wide_spin.png",
        tag="blg_ribbon_kink_wide_spin",
        emax=0.25,
        label="kink-localized",
    )

    # (b) kink-antikink, W = 4 nm
    W = 4.0
    model0, _ = blg.build_model(n_chains=N_CHAINS)
    y_center = 0.5 * (model0.system.y.min() + model0.system.y.max())
    centers = (y_center - W / 2.0, y_center + W / 2.0)
    model, lat = blg.build_model(
        n_chains=N_CHAINS,
        mass_profile=blg.kink_antikink(
            DELTA0, W, wall_width=WALL_WIDTH, y0=y_center
        ),
    )
    data = scan_case(
        model, lat, centers, 0.8, "blg_ribbon_kink_antikink_W4.0_wide_spin"
    )
    plot_case(
        data[0], data[1], data[3], data[4], data[5],
        title=f"Kink-antikink, W = {W:.1f} nm, {N_CHAINS} chains, "
              rf"$\Delta_0$={DELTA0:.2f} eV",
        caption=(
            rf"Kink-antikink, $W$={W:.1f} nm, $w$={WALL_WIDTH:.2f} nm, "
            rf"{N_CHAINS} zigzag chains; wall strips $\pm$0.8 nm, "
            rf"$P \geq {RATIO_MIN:.1f}\times$ uniform, "
            rf"$P-P_{{\rm edge}} \geq {EDGE_GUARD:.2f}$; "
            rf"shift-invert window $|E|\leq 0.50$ eV"
        ),
        png="blg_ribbon_kink_antikink_W4.0_wide_spin.png",
        tag="blg_ribbon_kink_antikink_W4.0_wide_spin",
        emax=0.50,
        label="wall-localized",
    )
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
