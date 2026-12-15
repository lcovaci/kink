"""
Bulk BLG near K at theta = 20 deg for several mass amplitudes.

SOC parameters from the graphene/MoS2 harmonic fit of
arXiv:2609.25305 at 20 degrees:
  lambda_SV = -0.465 meV, lambda_R = 0.204 meV.

Masses: Delta0 = 5, 50, 100 and 500 meV (Eq. S1 convention:
A sites -Delta0/2, B sites +Delta0/2).

Each panel shows the electron and hole bands together, E vs q near K,
coloured by <s_z>.

Outputs:
  blg_ribbon_bulk_mass_sweep_negsv.png
  blg_ribbon_bulk_mass_sweep_negsv_data.npz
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

THETA = 20.0
LAM_SV = -0.465e-3
LAM_R = 0.204e-3
DELTA0_VALUES = (5e-3, 50e-3, 100e-3, 500e-3)
Q_MAX = 0.50
N_Q = 101


def main():
    A = blg.A
    B2 = 4.0 * np.pi / (np.sqrt(3.0) * A)
    K = np.array([2.0 * np.pi / (3.0 * A), B2 / 2.0])
    u = K / np.linalg.norm(K)
    qs = np.linspace(-Q_MAX, Q_MAX, N_Q)

    data = {}
    for delta0 in DELTA0_VALUES:
        @pb.onsite_energy_modifier
        def mass(energy, y, sub_id):
            name = str(sub_id)
            if name.startswith("A"):
                energy -= delta0 / 2.0
            elif name.startswith("B"):
                energy += delta0 / 2.0
            return energy

        params = dict(blg.PARAMS)
        params["lam_sv"] = LAM_SV
        params["lam_R"] = LAM_R
        lat = blg.build_lattice(params)
        model = pb.Model(lat, pb.translational_symmetry(), mass)
        names, y, layer, up = blg.site_data(model, lat)
        solver = blg.make_solver(model)

        solver.set_wave_vector(K)
        Ek = np.sort(solver.eigenvalues)
        ec = Ek[Ek > 0][0]
        ev = Ek[Ek < 0][-1]
        print(
            f"Delta0={delta0*1e3:.0f} meV: K edges "
            f"{ec*1e3:+.1f} / {ev*1e3:+.1f} meV"
        )

        q_out, e_out, s_out = [], [], []
        for q in qs:
            solver.set_wave_vector(K + q * u)
            E = solver.eigenvalues
            V = solver.eigenvectors
            S = (np.sum(np.abs(V[up, :]) ** 2, axis=0)
                 - np.sum(np.abs(V[~up, :]) ** 2, axis=0))
            # the four low-energy bands (two conduction, two valence)
            pos = np.where(E > 0)[0]
            neg = np.where(E < 0)[0]
            ci = pos[np.argsort(E[pos])[:2]]
            vi = neg[np.argsort(E[neg])[::-1][:2]]
            for i in np.concatenate((vi, ci)):
                q_out.append(q)
                e_out.append(E[i] * 1e3)
                s_out.append(S[i])
        data[delta0] = (
            np.array(q_out), np.array(e_out), np.array(s_out)
        )

    np.savez(
        HERE / "blg_ribbon_bulk_mass_sweep_negsv_data.npz",
        delta0=np.array(DELTA0_VALUES),
        theta=THETA, lam_sv=LAM_SV, lam_r=LAM_R,
        **{
            f"d{int(round(d*1e3))}_{k}": data[d][i]
            for d in DELTA0_VALUES
            for i, k in enumerate(("q", "E", "S"))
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
    for ax, delta0 in zip(axes.ravel(), DELTA0_VALUES):
        q, e, s = data[delta0]
        sc = ax.scatter(
            q, e, c=s, cmap="RdBu_r", vmin=-1.0, vmax=1.0,
            s=8, linewidths=0, rasterized=True,
        )
        ax.axhline(0.0, color="0.6", lw=0.7)
        ax.axvline(0.0, color="0.75", lw=0.6, ls=":")
        ax.set_xlim(-Q_MAX, Q_MAX)
        ax.set_ylim(-650.0, 650.0)
        ax.set_xlabel(r"$q$ (nm$^{-1}$)")
        ax.set_ylabel("E (meV)")
        ax.set_title(rf"$\Delta_0$ = {delta0*1e3:.0f} meV")

    cbar = fig.colorbar(
        sc, ax=axes, fraction=0.025, pad=0.02,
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
        rf"Bulk BLG (negative $\lambda_{{SV}}$), $\theta$={THETA:.0f}$^\circ$: "
        rf"$\lambda_{{SV}}$={LAM_SV*1e3:+.3f}, "
        rf"$\lambda_R$={LAM_R*1e3:.3f} meV; electron and hole bands",
        fontsize=11.0,
    )
    fig.text(
        0.5, -0.012,
        f"{N_Q} q-points over $\\pm${Q_MAX:.2f} nm$^{{-1}}$; "
        "colour = $\\langle s_z\\rangle$; "
        "mass convention A:$-\\Delta_0/2$, B:$+\\Delta_0/2$",
        ha="center", fontsize=8,
    )
    fig.savefig(
        HERE / "blg_ribbon_bulk_mass_sweep_negsv.png", bbox_inches="tight"
    )
    plt.close(fig)
    print(f"saved {HERE / 'blg_ribbon_bulk_mass_sweep_negsv.png'}")


if __name__ == "__main__":
    main()
