"""
Bulk BLG bands near K for twist-angle-dependent SOC parameters.

The spin-valley and Rashba couplings are taken from the harmonic fit of
arXiv:2609.25305 (Table 3, graphene/MoS2, no charge-transfer dipole):

  lambda_SV(theta) = sum_i a_i cos(2 pi theta/120 (1+2i))
  lambda_R(theta)  = sum_i b_i cos(2 pi theta/60 i)

with a = (0.443, -0.218, 0.002, 0.049) meV and
     b = (0.159, -0.006, -0.069, 0.007) meV.

Four twist angles are shown: 0, 10, 20 and 30 degrees.
Bulk BLG with a uniform layer-symmetric mass Delta0 = 0.1 eV.
Top row: conduction doublet relative to its K edge.
Bottom row: valence doublet relative to its K edge (hole energy).
Colour: <s_z>.

Outputs:
  blg_ribbon_bulk_soc_angles.png
  blg_ribbon_bulk_soc_angles_data.npz
"""

import pathlib

import numpy as np
import pybinding as pb

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import blg_ribbon_model as blg

HERE = pathlib.Path(__file__).resolve().parent

ANGLES = (0, 10, 20, 30)
A_SV = np.array([0.443, -0.218, 0.002, 0.049])
A_R = np.array([0.159, -0.006, -0.069, 0.007])
DELTA0 = 0.10
Q_MAX = 0.50
N_Q = 101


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


def main():
    A = blg.A
    B2 = 4.0 * np.pi / (np.sqrt(3.0) * A)
    K = np.array([2.0 * np.pi / (3.0 * A), B2 / 2.0])
    u = K / np.linalg.norm(K)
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
        params["lam_sv"] = lam_sv(theta) * 1e-3
        params["lam_R"] = lam_r(theta) * 1e-3
        lat = blg.build_lattice(params)
        model = pb.Model(lat, pb.translational_symmetry(), mass)
        names, y, layer, up = blg.site_data(model, lat)
        solver = blg.make_solver(model)

        q_c, e_c, s_c = [], [], []
        q_v, e_v, s_v = [], [], []
        # reference edges at K (q = 0)
        solver.set_wave_vector(K)
        E0 = solver.eigenvalues
        pos0 = np.where(E0 > 0)[0]
        neg0 = np.where(E0 < 0)[0]
        e_ref_c = E0[pos0[np.argsort(E0[pos0])[0]]]
        e_ref_v = E0[neg0[np.argsort(E0[neg0])[::-1][0]]]
        for q in qs:
            solver.set_wave_vector(K + q * u)
            E = solver.eigenvalues
            V = solver.eigenvectors
            S = (np.sum(np.abs(V[up, :]) ** 2, axis=0)
                 - np.sum(np.abs(V[~up, :]) ** 2, axis=0))
            pos = np.where(E > 0)[0]
            neg = np.where(E < 0)[0]
            ci = pos[np.argsort(E[pos])[:2]]
            vi = neg[np.argsort(E[neg])[::-1][:2]]
            for i in ci:
                q_c.append(q)
                e_c.append((E[i] - e_ref_c) * 1e3)
                s_c.append(S[i])
            for i in vi:
                q_v.append(q)
                e_v.append((e_ref_v - E[i]) * 1e3)
                s_v.append(S[i])

        data[theta] = (
            np.array(q_c), np.array(e_c), np.array(s_c),
            np.array(q_v), np.array(e_v), np.array(s_v),
            e_ref_c, e_ref_v,
        )
        print(
            f"theta={theta:2d}  lamSV={lam_sv(theta):+.3f} meV  "
            f"lamR={lam_r(theta):.3f} meV  "
            f"Ec={e_ref_c*1e3:.2f} meV  Ev={e_ref_v*1e3:.2f} meV"
        )

    np.savez(
        HERE / "blg_ribbon_bulk_soc_angles_data.npz",
        angles=np.array(ANGLES),
        lam_sv=np.array([lam_sv(t) for t in ANGLES]),
        lam_r=np.array([lam_r(t) for t in ANGLES]),
        **{
            f"theta{t}_{k}": data[t][i]
            for t in ANGLES
            for i, k in enumerate(
                ("qc", "ec", "sc", "qv", "ev", "sv", "Erefc", "Erefv")
            )
        },
    )

    # ------------------------------------------------------------------ plot
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.labelsize": 10.5,
            "axes.titlesize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "figure.dpi": 120,
            "savefig.dpi": 300,
        }
    )
    fig, axes = plt.subplots(
        2, 2, figsize=(9.6, 7.4), sharex=True, sharey=True,
        constrained_layout=True,
    )
    for ax, theta in zip(axes.ravel(), ANGLES):
        qc, ec, sc, qv, ev, sv, e_ref_c, e_ref_v = data[theta]
        e_abs_c = e_ref_c * 1e3 + ec
        e_abs_v = e_ref_v * 1e3 - ev
        ax.scatter(
            qc, e_abs_c, c=sc, cmap="RdBu_r", vmin=-1.0, vmax=1.0,
            s=10, linewidths=0, rasterized=True,
        )
        ax.scatter(
            qv, e_abs_v, c=sv, cmap="RdBu_r", vmin=-1.0, vmax=1.0,
            s=10, linewidths=0, rasterized=True,
        )
        ax.axhline(0.0, color="0.6", lw=0.7)
        ax.axvline(0.0, color="0.75", lw=0.6, ls=":")
        ax.set_xlim(-Q_MAX, Q_MAX)
        ax.set_ylim(-300.0, 300.0)
        ax.set_xlabel(r"$q$ (nm$^{-1}$)")
        ax.set_ylabel("E (meV)")
        ax.set_title(
            rf"$\theta$={theta}$^\circ$: "
            rf"$\lambda_{{SV}}$={lam_sv(theta):+.2f}, "
            rf"$\lambda_R$={lam_r(theta):.2f} meV"
        )

    scat = axes.ravel()[0].collections[0]
    cbar = fig.colorbar(
        scat, ax=axes, fraction=0.025, pad=0.02,
        ticks=[-1, -0.5, 0, 0.5, 1],
    )
    cbar.set_label(r"$\langle s_z \rangle$")
    cbar.ax.set_yticklabels([r"$-1$", r"$-0.5$", r"$0$", r"$0.5$", r"$1$"])

    handles = [
        Line2D([], [], marker="o", ls="", markerfacecolor="tab:red",
               markeredgecolor="none", markersize=6, label="spin up"),
        Line2D([], [], marker="o", ls="", markerfacecolor="tab:blue",
               markeredgecolor="none", markersize=6, label="spin down"),
    ]
    axes[0, 0].legend(handles=handles, loc="upper left", frameon=False,
                      fontsize=8)

    fig.suptitle(
        "Bulk BLG near K: electron and hole bands with twist-angle SOC "
        "from arXiv:2609.25305 (graphene/MoS$_2$)",
        fontsize=11.5,
    )
    fig.text(
        0.5, -0.01,
        rf"$\Delta_0$={DELTA0:.2f} eV; {N_Q} q-points over "
        rf"$\pm${Q_MAX:.2f} nm$^{{-1}}$; both conduction and valence "
        "doublets shown",
        ha="center", fontsize=8,
    )
    fig.savefig(
        HERE / "blg_ribbon_bulk_soc_angles.png", bbox_inches="tight"
    )
    plt.close(fig)
    print(f"saved {HERE / 'blg_ribbon_bulk_soc_angles.png'}")


if __name__ == "__main__":
    main()
