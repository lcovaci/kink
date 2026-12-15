"""
Kink with 150 chains, lambda_sv = +0.2 meV, V_edge = 0.4 eV.

Same encoding as the previous figure:
  colour = <s_z> of the lower spin member,
  size   = kink weight P_kink (bulk and edge states at minimum size).

Two kink amplitudes: Delta0 = 0.1 and 0.05 eV.
Open ribbon, no seam; +0.4 eV onsite potential on the outer 1 nm.
q = +/-0.5 nm^-1, 101 points, |E| <= 0.4 eV.

Outputs:
  blg_ribbon_kink_150_lamsv02.png
  blg_ribbon_kink_150_lamsv02_d_<Delta0>_data.npz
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
LAM_SV = 0.2e-3        # eV, positive spin-valley coupling
DELTA0_VALUES = (0.10, 0.05)
WALL_WIDTH = 0.15
EDGE_POTENTIAL = 0.40
EDGE_WIDTH = 1.0
Q_MAX = 0.50
N_Q = 101
E_MAX = 0.40
KINK_HALF = 2.0
EDGE_HALF = 2.0
N_STATES = 160
PAIR_TOL = 0.001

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
    params["lam_sv"] = LAM_SV
    model0, _ = blg.build_model(n_chains=N_CHAINS)
    y_center = 0.5 * (model0.system.y.min() + model0.system.y.max())
    k_center = 2.0 * np.pi / (3.0 * blg.A)

    results = {}
    for delta0 in DELTA0_VALUES:
        model, lat = blg.build_model(
            n_chains=N_CHAINS,
            mass_profile=blg.single_kink(
                delta0, WALL_WIDTH, y0=y_center
            ),
            params=params,
            edge_potential=EDGE_POTENTIAL,
            edge_width=EDGE_WIDTH,
        )
        names, y, layer, up = blg.site_data(model, lat)
        kink = np.abs(y - y_center) < KINK_HALF
        edge = (y < y.min() + EDGE_HALF) | (y > y.max() - EDGE_HALF)
        solver = blg.make_window_solver(model, sigma=0.0, n_states=N_STATES)
        qs = np.linspace(-Q_MAX, Q_MAX, N_Q)

        for tag, k0 in (("K", k_center), ("K'", -k_center)):
            q_all, e_all, s_all, pk_all, pe_all = [], [], [], [], []
            for q in qs:
                solver.set_wave_vector([k0 + q, 0.0])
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
            results[(delta0, tag)] = (
                np.array(q_all), np.array(e_all), np.array(s_all),
                np.array(pk_all), np.array(pe_all),
            )
            print(f"Delta0={delta0:.2f} {tag}: {len(q_all)} states, "
                  f"{time.time() - t0:.1f} s")

        d = results[(delta0, "K")]
        dp = results[(delta0, "K'")]
        np.savez(
            HERE / f"blg_ribbon_kink_150_lamsv02_d_{delta0:.3f}_data.npz",
            q=qs,
            K_q=d[0], K_E=d[1], K_S=d[2], K_Pkink=d[3], K_Pedge=d[4],
            Kp_q=dp[0], Kp_E=dp[1], Kp_S=dp[2], Kp_Pkink=dp[3],
            Kp_Pedge=dp[4],
            delta0=delta0, n_chains=N_CHAINS, lam_sv=LAM_SV,
            edge_potential=EDGE_POTENTIAL,
        )

    # ------------------------------------------------------------------ plot
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.labelsize": 10.5,
            "axes.titlesize": 10.5,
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
        len(DELTA0_VALUES), 2, figsize=(12.2, 9.4), sharex=True,
        sharey=True, constrained_layout=True,
    )
    for row, delta0 in enumerate(DELTA0_VALUES):
        for col, tag in enumerate(("K", "K'")):
            ax = axes[row, col]
            q, e, s, pk, pe = results[(delta0, tag)]
            arr = lower_members(q, e, s, pk, pe)
            qq, ee, ss, pp, pe2 = arr.T
            loc = np.clip((pp - LOC_OFFSET) / LOC_SCALE, 0.0, 1.0)
            loc[pp < pe2] = 0.0
            sizes = S_MIN + (S_MAX - S_MIN) * loc
            sc = ax.scatter(
                qq, ee, c=ss, s=sizes, cmap="RdBu_r", vmin=-1.0,
                vmax=1.0, linewidths=0.2, edgecolors="0.35",
                rasterized=True, zorder=3,
            )
            ax.axhline(0.0, color="0.6", lw=0.6)
            ax.axvline(0.0, color="0.75", lw=0.6, ls=":")
            ax.set_xlim(-Q_MAX, Q_MAX)
            ax.set_ylim(-E_MAX, E_MAX)
            ax.set_title(
                rf"$\Delta_0$={delta0:.2f} eV, {tag} valley"
            )
            if row == len(DELTA0_VALUES) - 1:
                ax.set_xlabel(r"$q$ (nm$^{-1}$)")
            if col == 0:
                ax.set_ylabel("E (eV)")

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
                      fontsize=7.5, labelspacing=1.0)

    fig.suptitle(
        f"Isolated kink, {N_CHAINS} chains, "
        rf"$\lambda_{{\rm sv}}$={LAM_SV*1e3:+.1f} meV, "
        rf"$V_{{\rm edge}}$={EDGE_POTENTIAL:.1f} eV", fontsize=12,
    )
    fig.text(
        0.5, -0.015,
        f"colour = $\\langle s_z\\rangle$, size = kink weight; "
        f"$w$={WALL_WIDTH:.2f} nm; {N_Q} q-points over "
        rf"$\pm${Q_MAX:.1f} nm$^{{-1}}$; $|E|\leq{E_MAX:.1f}$ eV",
        ha="center", fontsize=8,
    )
    fig.savefig(
        HERE / "blg_ribbon_kink_150_lamsv02.png", bbox_inches="tight"
    )
    plt.close(fig)
    print(f"saved {HERE / 'blg_ribbon_kink_150_lamsv02.png'}")
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
