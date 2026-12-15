"""
Spin expectation <s_z> of the 2D bulk BLG bands near K and K'.

Same 8-band Hamiltonian as the ribbon studies (arXiv:2612.11955, Eq. S1):
gamma0, gamma1, gamma3, gamma4, Delta_d, U, lambda_int, lambda_sv and
lambda_R, with a uniform layer-symmetric staggered mass Delta0 = 0.1 eV
(the bulk value of the kink-antikink domains).

The spectrum is evaluated along a line through each valley, in the
Gamma -> K direction, over q in [-0.45, 0.45] nm^-1.  Each pair of
states is a spin doublet split by 0.1-0.3 meV at the valley; the plot
shows the lower-energy member of each doublet, colored by its <s_z>
(red = up, blue = down), the same convention as the ribbon figures.

Outputs:
  blg_ribbon_bulk_spin.png
  blg_ribbon_bulk_spin_data.npz
"""

import pathlib

import numpy as np
import pybinding as pb

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import blg_ribbon_model as blg

HERE = pathlib.Path(__file__).resolve().parent

DELTA0 = 0.10          # eV, uniform bulk mass
Q_MAX = 0.45           # nm^-1, half-range around each valley
N_Q = 241
E_WINDOW = 0.60        # eV, plotted energy window
PAIR_TOL = 0.002       # eV, spin-doublet grouping tolerance

A = blg.A
B2 = 4.0 * np.pi / (np.sqrt(3.0) * A)
VALLEYS = {
    # Match the ribbon labels: +2*pi/(3A) projected is K.
    "K": np.array([2.0 * np.pi / (3.0 * A), B2 / 2.0]),
    "K'": np.array([4.0 * np.pi / (3.0 * A), 0.0]),
}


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


def bulk_model(delta0=DELTA0):
    lat = blg.build_lattice()

    @pb.onsite_energy_modifier
    def mass(energy, y, sub_id):
        name = str(sub_id)
        # Eq. S1: A sites -Delta/2, B sites +Delta/2.
        if name.startswith("A"):
            energy -= delta0 / 2.0
        elif name.startswith("B"):
            energy += delta0 / 2.0
        return energy

    return pb.Model(lat, pb.translational_symmetry(), mass), lat


def lower_members(energies, spins, tol=PAIR_TOL):
    """Lower member of each adjacent spin doublet."""
    order = np.argsort(energies)
    e = energies[order]
    s = spins[order]
    keep = []
    i = 0
    while i < len(e) - 1:
        if abs(e[i + 1] - e[i]) <= tol:
            keep.append(i)          # lower-energy member of the pair
            i += 2
        else:
            keep.append(i)
            i += 1
    if i == len(e) - 1:
        keep.append(i)
    return e[keep], s[keep]


def main():
    model, lat = bulk_model()
    names, y, layer, up = blg.site_data(model, lat)
    down = ~up
    solver = blg.make_solver(model)

    data = {}
    for tag, k0 in VALLEYS.items():
        u = k0 / np.linalg.norm(k0)
        qs = np.linspace(-Q_MAX, Q_MAX, N_Q)
        e_low = np.empty((N_Q, 4))
        s_low = np.empty((N_Q, 4))
        e_all = np.empty((N_Q, model.system.num_sites))
        s_all = np.empty_like(e_all)
        for i, q in enumerate(qs):
            solver.set_wave_vector(k0 + q * u)
            energies = solver.eigenvalues
            vec = solver.eigenvectors
            spins = np.sum(np.abs(vec[up, :]) ** 2, axis=0) - np.sum(
                np.abs(vec[down, :]) ** 2, axis=0
            )
            e_all[i] = energies
            s_all[i] = spins
            el, sl = lower_members(energies, spins)
            n = min(len(el), e_low.shape[1])
            e_low[i, :n] = el[:n]
            s_low[i, :n] = sl[:n]
        data[tag] = dict(
            q=qs, E_lower=e_low, S_lower=s_low, E_all=e_all, S_all=s_all
        )
        print(f"{tag}: {len(qs)} k points, q in [{qs[0]:+.2f}, {qs[-1]:+.2f}]")

    np.savez(
        HERE / "blg_ribbon_bulk_spin_data.npz",
        delta0=DELTA0,
        K_q=data["K"]["q"],
        K_E_lower=data["K"]["E_lower"],
        K_S_lower=data["K"]["S_lower"],
        K_E_all=data["K"]["E_all"],
        K_S_all=data["K"]["S_all"],
        Kp_q=data["K'"]["q"],
        Kp_E_lower=data["K'"]["E_lower"],
        Kp_S_lower=data["K'"]["S_lower"],
        Kp_E_all=data["K'"]["E_all"],
        Kp_S_all=data["K'"]["S_all"],
        valley_K=VALLEYS["K"],
        valley_Kp=VALLEYS["K'"],
    )

    # ------------------------------------------------------------------ plot
    style()
    fig, axes = plt.subplots(
        1, 2, figsize=(11.4, 5.2), sharey=True, constrained_layout=True
    )
    for ax, tag, title, xlabel in zip(
        axes,
        ("K", "K'"),
        ("K valley", r"$K'$ valley"),
        (r"$q$ along $\Gamma \to K$ (nm$^{-1}$)",
         r"$q$ along $\Gamma \to K'$ (nm$^{-1}$)"),
    ):
        d = data[tag]
        q = d["q"]
        for n in range(d["E_lower"].shape[1]):
            mask = np.abs(d["E_lower"][:, n]) <= E_WINDOW
            ax.scatter(
                q[mask], d["E_lower"][mask, n],
                c=d["S_lower"][mask, n], cmap="RdBu_r",
                vmin=-1.0, vmax=1.0, s=7.0, linewidths=0,
                rasterized=True,
            )
        ax.axhline(0.0, color="0.6", lw=0.6)
        ax.axvline(0.0, color="0.75", lw=0.6, ls=":")
        ax.set_xlim(-Q_MAX, Q_MAX)
        ax.set_ylim(-E_WINDOW, E_WINDOW)
        ax.set_xlabel(xlabel)
        ax.set_title(title)

    axes[0].set_ylabel("E (eV)")
    fig.suptitle(
        "Bulk BLG: lower spin member of each doublet, "
        r"$\Delta_0$ = %.2f eV" % DELTA0,
        fontsize=12,
    )
    sm = plt.cm.ScalarMappable(
        cmap="RdBu_r", norm=plt.Normalize(vmin=-1.0, vmax=1.0)
    )
    cbar = fig.colorbar(
        sm, ax=axes, fraction=0.035, pad=0.02, ticks=[-1, -0.5, 0, 0.5, 1]
    )
    cbar.set_label(r"$\langle s_z \rangle$")
    cbar.ax.set_yticklabels([r"$-1$", r"$-0.5$", r"$0$", r"$0.5$", r"$1$"])

    fig.text(
        0.5, -0.015,
        "same 8-band Hamiltonian as the ribbon; uniform "
        f"$\\pm\\Delta_0$; spin doublets split by 0.08-0.3 meV at the "
        "valley; upper partners omitted",
        ha="center", fontsize=8.2,
    )
    fig.savefig(HERE / "blg_ribbon_bulk_spin.png", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {HERE / 'blg_ribbon_bulk_spin.png'}")
    print(f"saved {HERE / 'blg_ribbon_bulk_spin_data.npz'}")


if __name__ == "__main__":
    main()
