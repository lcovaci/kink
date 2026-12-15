"""
Isolated single-kink dispersions with a wider q and energy window.

Same open 100-chain ribbon and kink-minus-edge projection as
`kink_isolated_dispersions.py`, but with a larger range around K/K' and
a larger energy window so that the dispersing bulk bands are visible:

  q range   +/-0.10 nm^-1   (61 points, Delta q = 0.0033 nm^-1)
  E window  |E| <= 0.40 eV

Non-edge states in the window are drawn as small gray dots (bulk
background); kink-localized states are colored by <s_z>.  Edge states
(weight in the outer 2 nm above 0.25) are omitted from the background.

Outputs:
  blg_ribbon_kink_isolated_bulk_dispersions.png
  blg_ribbon_kink_isolated_bulk_d_<Delta0>_data.npz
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
WALL_WIDTH = 0.15
DELTA0_VALUES = (0.10, 0.05, 0.025)
Q_MAX = 0.20          # nm^-1
N_Q = 61              # 50% of the original 121
E_MAX = 0.50          # eV
KINK_HALF = 2.0       # nm
EDGE_HALF = 2.0       # nm
KINK_MIN = 0.15
KINK_EDGE_MIN = 0.05
EDGE_MAX = 0.30       # omit strongly edge-localized states from background
N_STATES = 160


def main():
    t0 = time.time()
    model0, _ = blg.build_model(n_chains=N_CHAINS)
    y_center = 0.5 * (model0.system.y.min() + model0.system.y.max())
    k_center = 2.0 * np.pi / (3.0 * blg.A)

    results = {}
    for delta0 in DELTA0_VALUES:
        data_path = (
            HERE / f"blg_ribbon_kink_isolated_bulk_d_{delta0:.3f}_data.npz"
        )
        if data_path.exists():
            d = np.load(data_path)
            if (
                float(d["delta0"]) == delta0
                and int(d["n_chains"]) == N_CHAINS
            ):
                for tag, prefix in (("K", "K"), ("K'", "Kp")):
                    results[(delta0, tag)] = (
                        d[f"{prefix}_q"], d[f"{prefix}_E"],
                        d[f"{prefix}_S"], d[f"{prefix}_kink_q"],
                        d[f"{prefix}_kink_E"], d[f"{prefix}_kink_S"],
                    )
                print(f"Delta0={delta0:.3f}: loaded cached scan")
                continue

        model, lat = blg.build_model(
            n_chains=N_CHAINS,
            mass_profile=blg.single_kink(
                delta0, WALL_WIDTH, y0=y_center
            ),
        )
        names, y, layer, up = blg.site_data(model, lat)
        kink = np.abs(y - y_center) < KINK_HALF
        edge = (y < y.min() + EDGE_HALF) | (y > y.max() - EDGE_HALF)
        solver = blg.make_window_solver(model, sigma=0.0, n_states=N_STATES)
        qs = np.linspace(-Q_MAX, Q_MAX, N_Q)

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
            results[(delta0, tag)] = (
                np.array(q_all), np.array(e_all), np.array(s_all),
                np.array(q_k), np.array(e_k), np.array(s_k),
            )
            print(f"Delta0={delta0:.3f} {tag}: {len(q_all)} window / "
                  f"{len(q_k)} kink points, {time.time() - t0:.1f} s")

        np.savez(
            data_path,
            q=qs,
            K_q=results[(delta0, "K")][0],
            K_E=results[(delta0, "K")][1],
            K_S=results[(delta0, "K")][2],
            K_kink_q=results[(delta0, "K")][3],
            K_kink_E=results[(delta0, "K")][4],
            K_kink_S=results[(delta0, "K")][5],
            Kp_q=results[(delta0, "K'")][0],
            Kp_E=results[(delta0, "K'")][1],
            Kp_S=results[(delta0, "K'")][2],
            Kp_kink_q=results[(delta0, "K'")][3],
            Kp_kink_E=results[(delta0, "K'")][4],
            Kp_kink_S=results[(delta0, "K'")][5],
            delta0=delta0,
            n_chains=N_CHAINS,
            y_center=y_center,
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
        len(DELTA0_VALUES), 2, figsize=(10.6, 10.0), sharex=True,
        sharey=True, constrained_layout=True,
    )
    for row, delta0 in enumerate(DELTA0_VALUES):
        for col, tag in enumerate(("K", "K'")):
            ax = axes[row, col]
            d = np.load(
                HERE / f"blg_ribbon_kink_isolated_bulk_d_{delta0:.3f}"
                       f"_data.npz"
            )
            prefix = "Kp" if tag == "K'" else "K"
            ax.scatter(
                d[f"{prefix}_q"], d[f"{prefix}_E"],
                s=2.0, c="0.55", alpha=0.60, linewidths=0,
                rasterized=True, zorder=1, label="bulk / non-edge",
            )
            sc = ax.scatter(
                d[f"{prefix}_kink_q"], d[f"{prefix}_kink_E"],
                c=d[f"{prefix}_kink_S"], cmap="RdBu_r",
                vmin=-1.0, vmax=1.0, s=9.0, linewidths=0,
                rasterized=True, zorder=3, label="kink-localized",
            )
            ax.axhline(0.0, color="0.6", lw=0.6)
            ax.axvline(0.0, color="0.75", lw=0.6, ls=":")
            ax.set_xlim(-Q_MAX, Q_MAX)
            ax.set_ylim(-E_MAX, E_MAX)
            ax.set_title(
                rf"$\Delta_0$={delta0:.3f} eV, {tag} valley"
            )
            if row == len(DELTA0_VALUES) - 1:
                ax.set_xlabel(r"$q$ (nm$^{-1}$)")
            if col == 0:
                ax.set_ylabel("E (eV)")
            if row == 0 and col == 0:
                ax.legend(loc="upper left", frameon=False, fontsize=7.5)

    cbar = fig.colorbar(
        sc, ax=axes, fraction=0.025, pad=0.02, ticks=[-1, -0.5, 0, 0.5, 1]
    )
    cbar.set_label(r"$\langle s_z \rangle$")
    cbar.ax.set_yticklabels([r"$-1$", r"$-0.5$", r"$0$", r"$0.5$", r"$1$"])

    fig.suptitle(
        f"Isolated kink, {N_CHAINS} open chains: kink bands and bulk "
        r"dispersion near $K$ and $K'$", fontsize=12,
    )
    fig.text(
        0.5, -0.018,
        f"$w$={WALL_WIDTH:.2f} nm; {N_Q} q-points over "
        rf"$\pm${Q_MAX:.2f} nm$^{{-1}}$; $|E|\leq {E_MAX:.2f}$ eV; "
        f"edge states (edge weight $\\geq${EDGE_MAX:.2f}) omitted",
        ha="center", fontsize=7.8,
    )
    fig.savefig(
        HERE / "blg_ribbon_kink_isolated_bulk_dispersions.png",
        bbox_inches="tight",
    )
    plt.close(fig)
    print(f"saved {HERE / 'blg_ribbon_kink_isolated_bulk_dispersions.png'}")
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
