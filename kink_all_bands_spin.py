"""
All ribbon bands near K and K' with their spin expectation.

Isolated kink in the open 100-chain ribbon, Delta0 = 0.1 eV, w = 0.15 nm.
q range +/-0.5 nm^-1 (101 points), energy window +/-0.4 eV.  Every state
in the window is kept (no interface or edge selection).  Each band is
represented by the lower-energy member of its spin doublet and colored
by <s_z>.

This shows why the kink-selected bands "stop": away from the valley the
wall state leaks into the bulk continuum, so its kink weight drops below
the selection threshold and it is no longer counted as an interface
state, although the band itself continues as a bulk resonance.

Outputs:
  blg_ribbon_kink_all_bands_spin.png
  blg_ribbon_kink_all_bands_spin_data.npz
"""

import pathlib
import time

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import blg_ribbon_model as blg

HERE = pathlib.Path(__file__).resolve().parent

N_CHAINS = 100
DELTA0 = 0.10
WALL_WIDTH = 0.15
Q_MAX = 0.50
N_Q = 101
E_MAX = 0.40
N_STATES = 160
PAIR_TOL = 0.001      # eV, spin-doublet grouping


def lower_members(q, e, s, tol=PAIR_TOL):
    q_out, e_out, s_out = [], [], []
    for qq in np.unique(q):
        m = q == qq
        order = np.argsort(e[m])
        ee, ss = e[m][order], s[m][order]
        i = 0
        while i < len(ee):
            j = i
            while j + 1 < len(ee) and ee[j + 1] - ee[i] <= tol:
                j += 1
            q_out.append(qq)
            e_out.append(ee[i])
            s_out.append(ss[i])
            i = j + 1
    return np.array(q_out), np.array(e_out), np.array(s_out)


def main():
    t0 = time.time()
    model0, _ = blg.build_model(n_chains=N_CHAINS)
    y_center = 0.5 * (model0.system.y.min() + model0.system.y.max())
    k_center = 2.0 * np.pi / (3.0 * blg.A)

    model, lat = blg.build_model(
        n_chains=N_CHAINS,
        mass_profile=blg.single_kink(DELTA0, WALL_WIDTH, y0=y_center),
    )
    names, y, layer, up = blg.site_data(model, lat)
    kink = np.abs(y - y_center) < 2.0
    edge = (y < y.min() + 2.0) | (y > y.max() - 2.0)
    solver = blg.make_window_solver(model, sigma=0.0, n_states=N_STATES)
    qs = np.linspace(-Q_MAX, Q_MAX, N_Q)

    data = {}
    for tag, k0 in (("K", k_center), ("K'", -k_center)):
        q_all, e_all, s_all, p_all, pe_all = [], [], [], [], []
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
                    p_all.append(P[i])
                    pe_all.append(Pe[i])
        data[tag] = (
            np.array(q_all), np.array(e_all), np.array(s_all),
            np.array(p_all), np.array(pe_all),
        )
        print(f"{tag}: {len(q_all)} states, {time.time() - t0:.1f} s")

    np.savez(
        HERE / "blg_ribbon_kink_all_bands_spin_data.npz",
        q=qs,
        K_q=data["K"][0], K_E=data["K"][1], K_S=data["K"][2],
        K_Pkink=data["K"][3], K_Pedge=data["K"][4],
        Kp_q=data["K'"][0], Kp_E=data["K'"][1], Kp_S=data["K'"][2],
        Kp_Pkink=data["K'"][3], Kp_Pedge=data["K'"][4],
        delta0=DELTA0, n_chains=N_CHAINS, y_center=y_center,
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
        1, 2, figsize=(12.2, 5.2), sharey=True, constrained_layout=True
    )
    for ax, tag, title in zip(
        axes, ("K", "K'"), ("K valley", r"$K'$ valley")
    ):
        q, e, s = data[tag][0], data[tag][1], data[tag][2]
        ql, el, sl = lower_members(q, e, s)
        ax.scatter(
            q, e, s=0.8, c="0.80", alpha=0.35, linewidths=0,
            rasterized=True, zorder=1, label="upper spin partners",
        )
        sc = ax.scatter(
            ql, el, c=sl, cmap="RdBu_r", vmin=-1.0, vmax=1.0,
            s=5.5, linewidths=0, rasterized=True, zorder=3,
            label="lower spin member",
        )
        ax.axhline(0.0, color="0.6", lw=0.6)
        ax.axvline(0.0, color="0.75", lw=0.6, ls=":")
        ax.set_xlim(-Q_MAX, Q_MAX)
        ax.set_ylim(-E_MAX, E_MAX)
        ax.set_xlabel(r"$q$ (nm$^{-1}$)")
        ax.set_title(title)
        if tag == "K":
            ax.set_ylabel("E (eV)")
            ax.legend(loc="upper left", frameon=False, fontsize=8,
                      markerscale=3)

    cbar = fig.colorbar(
        sc, ax=axes, fraction=0.035, pad=0.02, ticks=[-1, -0.5, 0, 0.5, 1]
    )
    cbar.set_label(r"$\langle s_z \rangle$")
    cbar.ax.set_yticklabels([r"$-1$", r"$-0.5$", r"$0$", r"$0.5$", r"$1$"])

    fig.suptitle(
        rf"Isolated kink, all bands, $\Delta_0$={DELTA0:.2f} eV: "
        r"spin expectation over $q=\pm0.5$ nm$^{-1}$", fontsize=12,
    )
    fig.text(
        0.5, -0.02,
        f"{N_CHAINS} open chains, $w$={WALL_WIDTH:.2f} nm; {N_Q} "
        rf"q-points; $|E|\leq{E_MAX:.1f}$ eV; every band shown, colored "
        "by the lower spin member",
        ha="center", fontsize=8,
    )
    fig.savefig(
        HERE / "blg_ribbon_kink_all_bands_spin.png", bbox_inches="tight"
    )
    plt.close(fig)
    print(f"saved {HERE / 'blg_ribbon_kink_all_bands_spin.png'}")
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
