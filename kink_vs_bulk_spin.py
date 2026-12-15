"""
Kink vs bulk spin character near K and K' over a wide q window.

Delta0 = 0.1 eV only.  Open 100-chain ribbon with the kink at the centre
(no seam).  q range +/-0.5 nm^-1, energy window +/-0.4 eV.  Bulk/non-edge
states are gray; kink-localized states are colored by <s_z>.

Outputs:
  blg_ribbon_kink_vs_bulk_spin.png
  blg_ribbon_kink_vs_bulk_spin_data.npz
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
Q_MAX = 0.50          # nm^-1
N_Q = 101
E_MAX = 0.40          # eV
KINK_HALF = 2.0       # nm
EDGE_HALF = 2.0       # nm
KINK_MIN = 0.15
KINK_EDGE_MIN = 0.05
EDGE_MAX = 0.30
N_STATES = 160
PAIR_TOL = 0.002


def lower_members(q, e, s, tol=PAIR_TOL):
    """Lower-energy member of each spin pair at every q."""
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

    data_path = HERE / "blg_ribbon_kink_vs_bulk_spin_data.npz"
    if data_path.exists():
        d = np.load(data_path)
        if float(d["delta0"]) == DELTA0 and int(d["n_chains"]) == N_CHAINS:
            data = {}
            for tag, prefix in (("K", "K"), ("K'", "Kp")):
                data[tag] = (
                    d[f"{prefix}_q"], d[f"{prefix}_E"], d[f"{prefix}_S"],
                    d[f"{prefix}_kink_q"], d[f"{prefix}_kink_E"],
                    d[f"{prefix}_kink_S"],
                )
            print("loaded cached scan")
            _plot(data)
            return

    model, lat = blg.build_model(
        n_chains=N_CHAINS,
        mass_profile=blg.single_kink(DELTA0, WALL_WIDTH, y0=y_center),
    )
    names, y, layer, up = blg.site_data(model, lat)
    kink = np.abs(y - y_center) < KINK_HALF
    edge = (y < y.min() + EDGE_HALF) | (y > y.max() - EDGE_HALF)
    solver = blg.make_window_solver(model, sigma=0.0, n_states=N_STATES)
    qs = np.linspace(-Q_MAX, Q_MAX, N_Q)

    data = {}
    for tag, k0 in (("K", k_center), ("K'", -k_center)):
        q_all, e_all, s_all = [], [], []
        q_k, e_k, s_k = [], [], []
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
                if abs(E[i]) > E_MAX:
                    continue
                if Pe[i] < EDGE_MAX:
                    q_all.append(q)
                    e_all.append(E[i])
                    s_all.append(S[i])
                if P[i] >= KINK_MIN and P[i] - Pe[i] >= KINK_EDGE_MIN:
                    q_k.append(q)
                    e_k.append(E[i])
                    s_k.append(S[i])
        data[tag] = (
            np.array(q_all), np.array(e_all), np.array(s_all),
            np.array(q_k), np.array(e_k), np.array(s_k),
        )
        print(f"{tag}: {len(q_all)} window / {len(q_k)} kink points, "
              f"{time.time() - t0:.1f} s")

    np.savez(
        data_path,
        q=qs,
        K_q=data["K"][0], K_E=data["K"][1], K_S=data["K"][2],
        K_kink_q=data["K"][3], K_kink_E=data["K"][4],
        K_kink_S=data["K"][5],
        Kp_q=data["K'"][0], Kp_E=data["K'"][1], Kp_S=data["K'"][2],
        Kp_kink_q=data["K'"][3], Kp_kink_E=data["K'"][4],
        Kp_kink_S=data["K'"][5],
        delta0=DELTA0, n_chains=N_CHAINS, y_center=y_center,
    )

    _plot(data)


def _plot(data):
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
        prefix = "Kp" if tag == "K'" else "K"
        ax.scatter(
            data[tag][0], data[tag][1], s=1.6, c="0.62", alpha=0.45,
            linewidths=0, rasterized=True, zorder=1,
            label="bulk / non-edge",
        )
        qk, ek, sk = lower_members(
            data[tag][3], data[tag][4], data[tag][5]
        )
        sc = ax.scatter(
            qk, ek, c=sk,
            cmap="RdBu_r", vmin=-1.0, vmax=1.0, s=9.0, linewidths=0,
            rasterized=True, zorder=3, label="kink-localized (lower)",
        )
        ax.axhline(0.0, color="0.6", lw=0.6)
        ax.axvline(0.0, color="0.75", lw=0.6, ls=":")
        ax.set_xlim(-Q_MAX, Q_MAX)
        ax.set_ylim(-E_MAX, E_MAX)
        ax.set_xlabel(r"$q$ (nm$^{-1}$)")
        ax.set_title(title)
        if tag == "K":
            ax.set_ylabel("E (eV)")
            ax.legend(loc="upper left", frameon=False, fontsize=8)

    cbar = fig.colorbar(
        sc, ax=axes, fraction=0.035, pad=0.02, ticks=[-1, -0.5, 0, 0.5, 1]
    )
    cbar.set_label(r"$\langle s_z \rangle$")
    cbar.ax.set_yticklabels([r"$-1$", r"$-0.5$", r"$0$", r"$0.5$", r"$1$"])

    fig.suptitle(
        rf"Isolated kink vs bulk, $\Delta_0$={DELTA0:.2f} eV: spin "
        r"character over $q=\pm0.5$ nm$^{-1}$", fontsize=12,
    )
    fig.text(
        0.5, -0.02,
        f"{N_CHAINS} open chains, $w$={WALL_WIDTH:.2f} nm; {N_Q} "
        rf"q-points; $|E|\leq{E_MAX:.1f}$ eV; gray = non-edge window "
        f"states (edge weight $<${EDGE_MAX:.2f})",
        ha="center", fontsize=8,
    )
    fig.savefig(HERE / "blg_ribbon_kink_vs_bulk_spin.png", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {HERE / 'blg_ribbon_kink_vs_bulk_spin.png'}")


if __name__ == "__main__":
    main()
