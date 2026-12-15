"""
Single kink defined by split gates (interlayer electric field).

Gate potentials:
  left region : top +V, bottom -V
  right region: top -V + dV, bottom +V + dV

So the layer potential U(y) = 2V * tanh((y-y0)/w) changes sign at the
kink (U = +2V left, -2V right), and the common-mode potential
V_cm(y) = dV * (1 + tanh((y-y0)/w)) / 2 changes from 0 (left) to dV
(right).  The common-mode difference dV is the in-plane potential step
("in-plane field") across the kink.

Model:
  top layer    onsite +=  U(y)/2 + V_cm(y)
  bottom layer onsite += -U(y)/2 + V_cm(y)
with V = 50 meV (layer potential U0 = 2V = 100 meV), w = 1 nm,
dV = 5, 10, 25, 50 meV.

100 chains, no staggered-mass kink, lambda_SV = 0.5 meV,
lambda_R = 0.1 meV, edge potential 0.4 eV.

K valley dispersion; colour = <s_z>, size = kink weight.

Outputs:
  blg_ribbon_kink_gate_field.png
  blg_ribbon_kink_gate_field_data.npz
"""

import pathlib
import time

import numpy as np
import pybinding as pb

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import blg_ribbon_model as blg

HERE = pathlib.Path(__file__).resolve().parent

N_CHAINS = 100
V_GATE = 0.050        # eV, top/bottom split-gate amplitude
WALL_WIDTH = 1.0      # nm, kink width
LAM_SV = 0.5e-3
LAM_R = 0.1e-3
EDGE_POT = 0.40
EDGE_WIDTH = 1.0
DV_MEV = (5.0, 10.0, 25.0, 50.0)
Q_MAX = 0.50
N_Q = 101
E_MAX = 0.25
KINK_HALF = 2.0
EDGE_HALF = 2.0
N_STATES = 160
PAIR_TOL = 0.002

S_MIN = 3.0
S_MAX = 30.0
LOC_OFFSET = 0.12
LOC_SCALE = 0.28


def lower_members(q, e, s, pk, pe, tol=PAIR_TOL):
    out = []
    for qq in np.unique(q):
        m = q == qq
        order = np.argsort(e[m])
        ee, ss = e[m][order], s[m][order]
        pp, pe2 = pk[m][order], pe[m][order]
        i = 0
        while i < len(ee):
            j = i
            while j + 1 < len(ee) and ee[j + 1] - ee[i] <= tol:
                j += 1
            out.append((qq, ee[i], ss[i], pp[i], pe2[i]))
            i = j + 1
    return np.array(out)


def main():
    t0 = time.time()
    params = dict(blg.PARAMS)
    params["U"] = 0.0
    params["lam_sv"] = LAM_SV
    params["lam_R"] = LAM_R
    lat = blg.build_lattice(params)
    model0, _ = blg.build_model(n_chains=N_CHAINS)
    ymin, ymax = model0.system.y.min(), model0.system.y.max()
    y0 = 0.5 * (ymin + ymax)
    k_center = 2.0 * np.pi / (3.0 * blg.A)
    qs = np.linspace(-Q_MAX, Q_MAX, N_Q)

    data = {}
    for dv_mev in DV_MEV:
        dv = dv_mev * 1e-3
        shape = pb.primitive(1, N_CHAINS)
        sym = pb.translational_symmetry(a1=True, a2=False)

        @pb.onsite_energy_modifier
        def gates(energy, y, sub_id):
            name = str(sub_id)
            s = np.tanh((y - y0) / WALL_WIDTH)
            U = 2.0 * V_GATE * s
            Vcm = dv * (1.0 + s) / 2.0
            if "1" in name:
                energy += U / 2.0 + Vcm
            elif "2" in name:
                energy -= U / 2.0 + Vcm
            return energy

        @pb.onsite_energy_modifier
        def edge_mod(energy, y):
            edge = (y < ymin + EDGE_WIDTH) | (y > ymax - EDGE_WIDTH)
            return energy + EDGE_POT * edge

        model = pb.Model(lat, shape, sym, gates, edge_mod)
        names, y, layer, up = blg.site_data(model, lat)
        kink = np.abs(y - y0) < KINK_HALF
        edge = (y < ymin + EDGE_HALF) | (y > ymax - EDGE_HALF)
        solver = blg.make_window_solver(model, sigma=0.0, n_states=N_STATES)

        q_all, e_all, s_all, pk_all, pe_all = [], [], [], [], []
        for q in qs:
            solver.set_wave_vector([k_center + q, 0.0])
            E = solver.eigenvalues
            V = solver.eigenvectors
            P = np.sum(np.abs(V[kink, :]) ** 2, axis=0)
            Pe = np.sum(np.abs(V[edge, :]) ** 2, axis=0)
            S = np.sum(np.abs(V[up, :]) ** 2, axis=0) - np.sum(
                np.abs(V[~up, :]) ** 2, axis=0
            )
            for i in range(len(E)):
                if abs(E[i]) <= E_MAX:
                    q_all.append(q)
                    e_all.append(E[i])
                    s_all.append(S[i])
                    pk_all.append(P[i])
                    pe_all.append(Pe[i])
        data[dv_mev] = (
            np.array(q_all), np.array(e_all), np.array(s_all),
            np.array(pk_all), np.array(pe_all),
        )
        print(f"dV={dv_mev:.0f} meV: {len(q_all)} states, "
              f"{time.time() - t0:.1f} s")

    np.savez(
        HERE / "blg_ribbon_kink_gate_field_data.npz",
        q=qs, dv_mev=np.array(DV_MEV), V_gate=V_GATE,
        wall_width=WALL_WIDTH,
        **{
            f"D{i}_{k}": data[dv][j]
            for i, dv in enumerate(DV_MEV)
            for j, k in enumerate(("q", "E", "S", "Pkink", "Pedge"))
        },
        lam_sv=LAM_SV, lam_R=LAM_R, edge_potential=EDGE_POT,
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
        2, 2, figsize=(10.2, 8.4), sharex=True, sharey=True,
        constrained_layout=True,
    )
    for ax, dv in zip(axes.ravel(), DV_MEV):
        q, e, s, pk, pe = data[dv]
        arr = lower_members(q, e, s, pk, pe)
        qq, ee, ss, pp, pe2 = arr.T
        loc = np.clip((pp - LOC_OFFSET) / LOC_SCALE, 0.0, 1.0)
        loc[pp < pe2] = 0.0
        sizes = S_MIN + (S_MAX - S_MIN) * loc
        sc = ax.scatter(
            qq, ee, c=ss, s=sizes, cmap="RdBu_r", vmin=-1.0, vmax=1.0,
            linewidths=0.2, edgecolors="0.35", rasterized=True, zorder=3,
        )
        ax.axhline(0.0, color="0.6", lw=0.6)
        ax.axvline(0.0, color="0.75", lw=0.6, ls=":")
        ax.set_xlim(-Q_MAX, Q_MAX)
        ax.set_ylim(-E_MAX, E_MAX)
        ax.set_xlabel(r"$q$ (nm$^{-1}$)")
        ax.set_ylabel("E (eV)")
        ax.set_title(rf"$\Delta V$ = {dv:.0f} meV")

    cbar = fig.colorbar(
        sc, ax=axes, fraction=0.025, pad=0.02, ticks=[-1, -0.5, 0, 0.5, 1]
    )
    cbar.set_label(r"$\langle s_z \rangle$")
    cbar.ax.set_yticklabels([r"$-1$", r"$-0.5$", r"$0$", r"$0.5$", r"$1$"])

    handles = [
        Line2D([], [], marker="o", ls="", markerfacecolor="0.6",
               markeredgecolor="0.35", markersize=np.sqrt(S_MIN),
               label="bulk / edge (min)"),
        Line2D([], [], marker="o", ls="", markerfacecolor="0.6",
               markeredgecolor="0.35", markersize=np.sqrt(0.5 * S_MAX),
               label="kink 50%"),
        Line2D([], [], marker="o", ls="", markerfacecolor="0.6",
               markeredgecolor="0.35", markersize=np.sqrt(S_MAX),
               label="kink 100%"),
    ]
    axes[0, 0].legend(handles=handles, loc="upper left", frameon=False,
                      fontsize=8, labelspacing=1.0)

    fig.suptitle(
        f"Split-gate kink (U(y)=2V tanh, V={V_GATE*1e3:.0f} meV, "
        f"w={WALL_WIDTH:.0f} nm), {N_CHAINS} chains: common-mode "
        rf"$\Delta V$ step, $\lambda_{{SV}}$={LAM_SV*1e3:.1f} meV, "
        rf"$\lambda_R$={LAM_R*1e3:.1f} meV",
        fontsize=10.0,
    )
    fig.text(
        0.5, -0.015,
        "top: +V (left) / -V+dV (right); bottom: -V (left) / +V+dV (right); "
        rf"K valley; $V_{{\rm edge}}$={EDGE_POT:.1f} eV; {N_Q} q-points; "
        rf"$|E|\leq{E_MAX:.2f}$ eV",
        ha="center", fontsize=8,
    )
    fig.savefig(
        HERE / "blg_ribbon_kink_gate_field.png", bbox_inches="tight"
    )
    plt.close(fig)
    print(f"saved {HERE / 'blg_ribbon_kink_gate_field.png'}")
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
