"""
Kink with 100 chains, lambda_sv=+0.2 meV, no edge potential, and the
hanging atoms of ONE layer removed at both edges.

The top (proximitized) layer terminates with A1 at the bottom edge and
B1 at the top edge.  Those outermost top-layer atoms are removed; the
bottom layer keeps its full termination.  This removes the armchair
edge states while leaving the kink states.

Encoding as before:
  colour = <s_z> of the lower spin member,
  size   = kink weight P_kink (bulk/edge at minimum size).

Delta0 = 0.1 eV, open ribbon, V_edge = 0.
q = +/-0.5 nm^-1, 101 points, |E| <= 0.4 eV.

Outputs:
  blg_ribbon_kink_100_lamsv02_topremove.png
  blg_ribbon_kink_100_lamsv02_topremove_data.npz
"""

import pathlib
import time

import numpy as np
from scipy.sparse.linalg import eigsh

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import blg_ribbon_model as blg

HERE = pathlib.Path(__file__).resolve().parent

N_CHAINS = 100
DELTA0 = 0.10
LAM_SV = 0.2e-3
WALL_WIDTH = 0.15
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

    model, lat = blg.build_model(
        n_chains=N_CHAINS,
        mass_profile=blg.single_kink(DELTA0, WALL_WIDTH, y0=y_center),
        params=params,
    )
    names, y, layer, up = blg.site_data(model, lat)
    ymin, ymax = y.min(), y.max()
    # remove the outermost top-layer atoms at both edges
    remove = layer & ((y > ymax - 0.05) | (y < ymin + 0.15))
    keep = ~remove
    print(f"removed {remove.sum()} top-layer edge sites")
    for n_, y_ in zip(names[remove], y[remove]):
        print(f"  {n_}  y={y_:.3f}")

    kink = np.abs(y - y_center) < KINK_HALF
    edge = (y < ymin + EDGE_HALF) | (y > ymax - EDGE_HALF)
    n_sites = len(y)
    k_reduced = min(N_STATES, keep.sum() - 2)
    qs = np.linspace(-Q_MAX, Q_MAX, N_Q)

    def solve(k):
        model.set_wave_vector([k, 0.0])
        h = model.hamiltonian.tocsr().astype(np.complex128)
        hk = h[keep][:, keep]
        vals, vecs = eigsh(
            hk, k=k_reduced, sigma=0.0, which="LM", tol=1e-10,
            maxiter=10000,
        )
        order = np.argsort(vals)
        vals, vecs = vals[order], vecs[:, order]
        full = np.zeros((n_sites, len(vals)), dtype=np.complex128)
        full[keep, :] = vecs
        return vals, full

    data = {}
    for tag, k0 in (("K", k_center), ("K'", -k_center)):
        q_all, e_all, s_all, pk_all, pe_all = [], [], [], [], []
        for q in qs:
            E, V = solve(k0 + q)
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
        data[tag] = (
            np.array(q_all), np.array(e_all), np.array(s_all),
            np.array(pk_all), np.array(pe_all),
        )
        print(f"{tag}: {len(q_all)} states, {time.time() - t0:.1f} s")

    np.savez(
        HERE / "blg_ribbon_kink_100_lamsv02_topremove_data.npz",
        q=qs,
        K_q=data["K"][0], K_E=data["K"][1], K_S=data["K"][2],
        K_Pkink=data["K"][3], K_Pedge=data["K"][4],
        Kp_q=data["K'"][0], Kp_E=data["K'"][1], Kp_S=data["K'"][2],
        Kp_Pkink=data["K'"][3], Kp_Pedge=data["K'"][4],
        delta0=DELTA0, n_chains=N_CHAINS, lam_sv=LAM_SV,
        removed_top_edges=True,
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
        q, e, s, pk, pe = data[tag]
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
               label="kink 50%"),
        Line2D([], [], marker="o", ls="", markerfacecolor="0.6",
               markeredgecolor="0.35", markersize=np.sqrt(S_MAX),
               label="kink 100%"),
    ]
    axes[0].legend(handles=handles, loc="upper left", frameon=False,
                   fontsize=8, labelspacing=1.0)

    fig.suptitle(
        f"Isolated kink, {N_CHAINS} chains, "
        rf"$\lambda_{{\rm sv}}$={LAM_SV*1e3:+.1f} meV, "
        rf"$\Delta_0$={DELTA0:.2f} eV; top-layer edge atoms removed",
        fontsize=11.5,
    )
    fig.text(
        0.5, -0.02,
        f"colour = $\\langle s_z\\rangle$, size = kink weight; "
        f"$w$={WALL_WIDTH:.2f} nm; {N_Q} q-points; "
        rf"$|E|\leq{E_MAX:.1f}$ eV",
        ha="center", fontsize=8,
    )
    fig.savefig(
        HERE / "blg_ribbon_kink_100_lamsv02_topremove.png",
        bbox_inches="tight",
    )
    plt.close(fig)
    print(f"saved {HERE / 'blg_ribbon_kink_100_lamsv02_topremove.png'}")
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
