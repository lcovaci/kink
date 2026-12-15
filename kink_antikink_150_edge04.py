"""
Kink-antikink in a 150-chain ribbon with V_edge=0.4 eV.

Parameters:
  width        150 chains
  edge         +0.4 eV on the outer 1 nm
  profile      kink-antikink, W = 4 nm, Delta0 = 0.1 eV, w = 0.15 nm
  lambda_SV    +1.0 meV
  lambda_R     +0.3 meV

Encoding:
  colour = <s_z> of the lower spin member,
  size   = wall weight P_wall (bulk/edge/centre states at minimum size).

q = +/-0.5 nm^-1, 101 points, |E| <= 0.4 eV.

Outputs:
  blg_ribbon_kink_antikink_150_edge04.png
  blg_ribbon_kink_antikink_150_edge04_data.npz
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

N_CHAINS = 150
DELTA0 = 0.10
W_DOMAIN = 4.0
WALL_WIDTH = 0.15
LAM_SV = 1.0e-3
LAM_R = 0.3e-3
EDGE_POT = 0.40
EDGE_WIDTH = 1.0
Q_MAX = 0.50
N_Q = 101
E_MAX = 0.40
STRIP_HALF = 0.8
EDGE_HALF = 2.0
N_STATES = 160
PAIR_TOL = 0.002

S_MIN = 3.0
S_MAX = 30.0
LOC_OFFSET = 0.12
LOC_SCALE = 0.28


def lower_members(q, e, s, pw, pe, tol=PAIR_TOL):
    out = []
    for qq in np.unique(q):
        m = q == qq
        order = np.argsort(e[m])
        ee, ss = e[m][order], s[m][order]
        pp, pe2 = pw[m][order], pe[m][order]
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
    params["lam_sv"] = LAM_SV
    params["lam_R"] = LAM_R
    model0, _ = blg.build_model(n_chains=N_CHAINS)
    y_center = 0.5 * (model0.system.y.min() + model0.system.y.max())
    k_center = 2.0 * np.pi / (3.0 * blg.A)
    centers = (y_center - W_DOMAIN / 2.0, y_center + W_DOMAIN / 2.0)

    model, lat = blg.build_model(
        n_chains=N_CHAINS,
        mass_profile=blg.kink_antikink(
            DELTA0, W_DOMAIN, wall_width=WALL_WIDTH, y0=y_center
        ),
        params=params,
        edge_potential=EDGE_POT,
        edge_width=EDGE_WIDTH,
    )
    names, y, layer, up = blg.site_data(model, lat)
    wall = blg.interface_mask(y, centers, STRIP_HALF)
    edge = (y < y.min() + EDGE_HALF) | (y > y.max() - EDGE_HALF)
    solver = blg.make_window_solver(model, sigma=0.0, n_states=N_STATES)
    qs = np.linspace(-Q_MAX, Q_MAX, N_Q)

    data = {}
    for tag, k0 in (("K", k_center), ("K'", -k_center)):
        q_all, e_all, s_all, pw_all, pe_all = [], [], [], [], []
        for q in qs:
            solver.set_wave_vector([k0 + q, 0.0])
            E = solver.eigenvalues
            V = solver.eigenvectors
            P = np.sum(np.abs(V[wall, :]) ** 2, axis=0)
            Pe = np.sum(np.abs(V[edge, :]) ** 2, axis=0)
            S = np.sum(np.abs(V[up, :]) ** 2, axis=0) - np.sum(
                np.abs(V[~up, :]) ** 2, axis=0
            )
            for i in range(len(E)):
                if abs(E[i]) <= E_MAX:
                    q_all.append(q)
                    e_all.append(E[i])
                    s_all.append(S[i])
                    pw_all.append(P[i])
                    pe_all.append(Pe[i])
        data[tag] = (
            np.array(q_all), np.array(e_all), np.array(s_all),
            np.array(pw_all), np.array(pe_all),
        )
        print(f"{tag}: {len(q_all)} states, {time.time() - t0:.1f} s")

    np.savez(
        HERE / "blg_ribbon_kink_antikink_150_edge04_data.npz",
        q=qs,
        K_q=data["K"][0], K_E=data["K"][1], K_S=data["K"][2],
        K_Pwall=data["K"][3], K_Pedge=data["K"][4],
        Kp_q=data["K'"][0], Kp_E=data["K'"][1], Kp_S=data["K'"][2],
        Kp_Pwall=data["K'"][3], Kp_Pedge=data["K'"][4],
        delta0=DELTA0, W_domain=W_DOMAIN, n_chains=N_CHAINS,
        lam_sv=LAM_SV, lam_R=LAM_R, edge_potential=EDGE_POT,
    )

    # ------------------------------------------------------------------ plot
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
    fig, axes = plt.subplots(
        1, 2, figsize=(12.2, 5.4), sharey=True, constrained_layout=True
    )
    for ax, tag, title in zip(
        axes, ("K", "K'"), ("K valley", r"$K'$ valley")
    ):
        q, e, s, pw, pe = data[tag]
        arr = lower_members(q, e, s, pw, pe)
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
        ax.set_title(title)
        if tag == "K":
            ax.set_ylabel("E (eV)")

    cbar = fig.colorbar(
        sc, ax=axes, fraction=0.035, pad=0.02, ticks=[-1, -0.5, 0, 0.5, 1]
    )
    cbar.set_label(r"$\langle s_z \rangle$")
    cbar.ax.set_yticklabels([r"$-1$", r"$-0.5$", r"$0$", r"$0.5$", r"$1$"])

    handles = [
        Line2D([], [], marker="o", ls="", markerfacecolor="0.6",
               markeredgecolor="0.35", markersize=np.sqrt(S_MIN),
               label="bulk / edge (min)"),
        Line2D([], [], marker="o", ls="", markerfacecolor="0.6",
               markeredgecolor="0.35", markersize=np.sqrt(0.5 * S_MAX),
               label="wall 50%"),
        Line2D([], [], marker="o", ls="", markerfacecolor="0.6",
               markeredgecolor="0.35", markersize=np.sqrt(S_MAX),
               label="wall 100%"),
    ]
    axes[0].legend(handles=handles, loc="upper left", frameon=False,
                   fontsize=8, labelspacing=1.0)

    fig.suptitle(
        f"Kink-antikink, {N_CHAINS} chains, W={W_DOMAIN:.0f} nm, "
        rf"$\Delta_0$={DELTA0:.2f} eV, "
        rf"$\lambda_{{SV}}$={LAM_SV*1e3:+.1f} meV, "
        rf"$\lambda_R$={LAM_R*1e3:.1f} meV, "
        rf"$V_{{\rm edge}}$={EDGE_POT:.1f} eV",
        fontsize=10.5,
    )
    fig.text(
        0.5, -0.02,
        f"colour = $\\langle s_z\\rangle$, size = wall weight; "
        f"{N_Q} q-points over $\\pm${Q_MAX:.1f} nm$^{{-1}}$; "
        rf"$|E|\leq{E_MAX:.1f}$ eV",
        ha="center", fontsize=8,
    )
    fig.savefig(
        HERE / "blg_ribbon_kink_antikink_150_edge04.png",
        bbox_inches="tight",
    )
    plt.close(fig)
    print(f"saved {HERE / 'blg_ribbon_kink_antikink_150_edge04.png'}")
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
