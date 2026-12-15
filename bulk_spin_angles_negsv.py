"""
Bulk BLG spin-resolved bands for negative twist-angle SOC (arXiv:2609.25305).

Same style as the earlier bulk spin plot:
  K valley (left) and K' valley (right), E vs q, lower member of each
  spin doublet coloured by <s_z>.

Four twist angles, using the graphene/MoS2 harmonic fit of Table 3:
  lambda_SV(theta) = sum_i a_i cos(2 pi theta/120 (1+2i))
  lambda_R(theta)  = sum_i b_i cos(2 pi theta/60 i)

Bulk BLG with uniform Delta0 = 0.1 eV.

Outputs:
  blg_ribbon_bulk_spin_angles_negsv.png
  blg_ribbon_bulk_spin_angles_negsv_data.npz
"""

import pathlib

import numpy as np
import pybinding as pb

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import blg_ribbon_model as blg

HERE = pathlib.Path(__file__).resolve().parent

ANGLES = (0, 10, 20, 30)
A_SV = np.array([0.443, -0.218, 0.002, 0.049])
A_R = np.array([0.159, -0.006, -0.069, 0.007])
DELTA0 = 0.10
Q_MAX = 0.40
N_Q = 81
PAIR_TOL = 0.002


def lam_sv(theta):
    return sum(
        A_SV[i] * np.cos(2 * np.pi * theta / 120.0 * (1 + 2 * i))
        for i in range(4)
    )


def lam_r(theta):
    return sum(
        A_R[i] * np.cos(2 * np.pi * theta / 60.0 * i)
        for i in range(4)
    )


def lower_members(E, S, tol=PAIR_TOL):
    order = np.argsort(E)
    ee, ss = E[order], S[order]
    keep = []
    i = 0
    while i < len(ee):
        j = i
        while j + 1 < len(ee) and ee[j + 1] - ee[i] <= tol:
            j += 1
        keep.append(i)
        i = j + 1
    return ee[keep], ss[keep]


def main():
    A = blg.A
    B2 = 4.0 * np.pi / (np.sqrt(3.0) * A)
    valleys = (
        ("K", np.array([2.0 * np.pi / (3.0 * A), B2 / 2.0])),
        ("K'", np.array([4.0 * np.pi / (3.0 * A), 0.0])),
    )
    qs = np.linspace(-Q_MAX, Q_MAX, N_Q)

    @pb.onsite_energy_modifier
    def mass(energy, y, sub_id):
        name = str(sub_id)
        if name.startswith("A"):
            energy -= DELTA0 / 2.0
        elif name.startswith("B"):
            energy += DELTA0 / 2.0
        return energy

    data = {}
    for theta in ANGLES:
        params = dict(blg.PARAMS)
        params["lam_sv"] = -lam_sv(theta) * 1e-3
        params["lam_R"] = lam_r(theta) * 1e-3
        lat = blg.build_lattice(params)
        model = pb.Model(lat, pb.translational_symmetry(), mass)
        names, y, layer, up = blg.site_data(model, lat)
        solver = blg.make_solver(model)
        for tag, k0 in valleys:
            u = k0 / np.linalg.norm(k0)
            q_out, e_out, s_out = [], [], []
            for q in qs:
                solver.set_wave_vector(k0 + q * u)
                E = solver.eigenvalues
                V = solver.eigenvectors
                S = (np.sum(np.abs(V[up, :]) ** 2, axis=0)
                     - np.sum(np.abs(V[~up, :]) ** 2, axis=0))
                el, sl = lower_members(E, S)
                q_out.extend([q] * len(el))
                e_out.extend(el)
                s_out.extend(sl)
            data[(theta, tag)] = (
                np.array(q_out), np.array(e_out) * 1e3, np.array(s_out)
            )

    np.savez(
        HERE / "blg_ribbon_bulk_spin_angles_negsv_data.npz",
        angles=np.array(ANGLES),
        lam_sv=-np.array([lam_sv(t) for t in ANGLES]),
        lam_r=np.array([lam_r(t) for t in ANGLES]),
        **{
            f"theta{t}_{tag}_{k}": data[(t, key)][i]
            for t in ANGLES
            for tag, key in (("K", "K"), ("Kp", "K'"))
            for i, k in enumerate(("q", "E", "S"))
        },
    )

    # ------------------------------------------------------------------ plot
    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.labelsize": 10.0,
            "axes.titlesize": 9.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "figure.dpi": 120,
            "savefig.dpi": 300,
        }
    )
    fig, axes = plt.subplots(
        2, len(ANGLES), figsize=(14.0, 6.6), sharex=True, sharey=True,
        constrained_layout=True,
    )
    for col, theta in enumerate(ANGLES):
        for row, (tag, key) in enumerate((("K", "K"), ("K'", "Kp"))):
            ax = axes[row, col]
            q, e, s = data[(theta, tag)]
            sc = ax.scatter(
                q, e, c=s, cmap="RdBu_r", vmin=-1.0, vmax=1.0,
                s=5.0, linewidths=0, rasterized=True,
            )
            ax.axhline(0.0, color="0.6", lw=0.6)
            ax.axvline(0.0, color="0.75", lw=0.6, ls=":")
            ax.set_xlim(-Q_MAX, Q_MAX)
            ax.set_ylim(-600.0, 600.0)
            if row == 0:
                ax.set_title(
                    rf"$\theta$={theta}$^\circ$: "
                    rf"$\lambda_{{SV}}$={-lam_sv(theta):+.2f}, "
                    rf"$\lambda_R$={lam_r(theta):.2f} meV"
                )
            else:
                ax.set_xlabel(r"$q$ (nm$^{-1}$)")
            if col == 0:
                ax.set_ylabel("E (meV)")
            ax.text(
                0.03, 0.94, tag, transform=ax.transAxes, fontsize=10,
                va="top", ha="left",
            )

    cbar = fig.colorbar(
        sc, ax=axes, fraction=0.02, pad=0.015,
        ticks=[-1, -0.5, 0, 0.5, 1],
    )
    cbar.set_label(r"$\langle s_z \rangle$")
    cbar.ax.set_yticklabels([r"$-1$", r"$-0.5$", r"$0$", r"$0.5$", r"$1$"])

    fig.suptitle(
        "Bulk BLG: lower spin member of each doublet, negative twist-angle "
        "SOC from arXiv:2609.25305 (graphene/MoS$_2$), "
        rf"$\Delta_0$={DELTA0:.2f} eV",
        fontsize=11.0,
    )
    fig.text(
        0.5, -0.015,
        f"top row: K valley, bottom row: K' valley; {N_Q} q-points over "
        rf"$\pm${Q_MAX:.1f} nm$^{{-1}}$; upper spin partners omitted",
        ha="center", fontsize=8,
    )
    fig.savefig(
        HERE / "blg_ribbon_bulk_spin_angles_negsv.png", bbox_inches="tight"
    )
    plt.close(fig)
    print(f"saved {HERE / 'blg_ribbon_bulk_spin_angles_negsv.png'}")


if __name__ == "__main__":
    main()
