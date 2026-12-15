"""
Isolated single-kink dispersions near K and K' (no seam).

A single monotonic kink cannot be periodic in the width direction: the
wrap connects -Delta0 to +Delta0 and creates a compensating wall.  Here
we instead use the open 100-chain ribbon (21.4 nm wide), put the kink at
the ribbon centre, and keep the zigzag direction periodic.  The two
armchair edges are ~10 nm away from the kink; edge states are removed by
requiring the wavefunction weight in a 2 nm window around the kink to
exceed the weight in the outer 2 nm of each edge.

This isolates the kink bound states without a seam.  The k-grid around
each Dirac point is half the previous resolution: 61 points over
q = +/-0.06 nm^-1 instead of 121.

Outputs:
  blg_ribbon_kink_isolated_dispersions.png
  blg_ribbon_kink_isolated_d_<Delta0>_data.npz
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
Q_MAX = 0.06          # nm^-1
N_Q = 61              # 50% of the previous 121 points
E_MAX = 0.25          # eV, window containing both kink levels
KINK_HALF = 2.0       # nm, kink localization window
EDGE_HALF = 2.0       # nm, outer edge region
KINK_MIN = 0.15       # minimum weight in the kink window
KINK_EDGE_MIN = 0.05  # kink weight minus edge weight
N_STATES = 96


def main():
    t0 = time.time()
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
        )
        names, y, layer, up = blg.site_data(model, lat)
        kink = np.abs(y - y_center) < KINK_HALF
        edge = (y < y.min() + EDGE_HALF) | (y > y.max() - EDGE_HALF)
        solver = blg.make_window_solver(model, sigma=0.0, n_states=N_STATES)
        qs = np.linspace(-Q_MAX, Q_MAX, N_Q)

        for tag, k0 in (("K", k_center), ("K'", -k_center)):
            q_out, e_out, s_out = [], [], []
            for q in qs:
                solver.set_wave_vector([k0 + q, 0.0])
                E = solver.eigenvalues
                V = solver.eigenvectors
                P = np.sum(np.abs(V[kink, :]) ** 2, axis=0)
                Pe = np.sum(np.abs(V[edge, :]) ** 2, axis=0)
                S = np.sum(np.abs(V[up, :]) ** 2, axis=0) - np.sum(
                    np.abs(V[~up, :]) ** 2, axis=0
                )
                cand = np.where(
                    (np.abs(E) <= E_MAX)
                    & (P >= KINK_MIN)
                    & (P - Pe >= KINK_EDGE_MIN)
                )[0]
                for i in cand:
                    q_out.append(q)
                    e_out.append(E[i])
                    s_out.append(S[i])
            results[(delta0, tag)] = (
                np.array(q_out), np.array(e_out), np.array(s_out)
            )
            print(f"Delta0={delta0:.3f} {tag}: {len(q_out)} points, "
                  f"{time.time() - t0:.1f} s")

        np.savez(
            HERE / f"blg_ribbon_kink_isolated_d_{delta0:.3f}_data.npz",
            q=qs,
            K_q=results[(delta0, "K")][0],
            K_E=results[(delta0, "K")][1],
            K_S=results[(delta0, "K")][2],
            Kp_q=results[(delta0, "K'")][0],
            Kp_E=results[(delta0, "K'")][1],
            Kp_S=results[(delta0, "K'")][2],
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
        len(DELTA0_VALUES), 2, figsize=(10.6, 9.0), sharex=True,
        sharey=True, constrained_layout=True,
    )
    for row, delta0 in enumerate(DELTA0_VALUES):
        for col, tag in enumerate(("K", "K'")):
            ax = axes[row, col]
            d = np.load(
                HERE / f"blg_ribbon_kink_isolated_d_{delta0:.3f}_data.npz"
            )
            prefix = "Kp" if tag == "K'" else "K"
            q = d[f"{prefix}_q"]
            e = d[f"{prefix}_E"]
            s = d[f"{prefix}_S"]
            sc = ax.scatter(
                q, e, c=s, cmap="RdBu_r", vmin=-1.0, vmax=1.0,
                s=10.0, linewidths=0, rasterized=True,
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

    cbar = fig.colorbar(
        sc, ax=axes, fraction=0.025, pad=0.02, ticks=[-1, -0.5, 0, 0.5, 1]
    )
    cbar.set_label(r"$\langle s_z \rangle$")
    cbar.ax.set_yticklabels([r"$-1$", r"$-0.5$", r"$0$", r"$0.5$", r"$1$"])

    fig.suptitle(
        f"Isolated kink, {N_CHAINS} open chains (no seam): "
        r"dispersion near $K$ and $K'$", fontsize=12,
    )
    fig.text(
        0.5, -0.018,
        f"$w$={WALL_WIDTH:.2f} nm; edge states removed by the kink-minus-"
        f"edge weight criterion; {N_Q} q-points per valley; "
        rf"shift-invert window $|E|\leq {E_MAX:.2f}$ eV",
        ha="center", fontsize=7.8,
    )
    fig.savefig(
        HERE / "blg_ribbon_kink_isolated_dispersions.png",
        bbox_inches="tight",
    )
    plt.close(fig)
    print(f"saved {HERE / 'blg_ribbon_kink_isolated_dispersions.png'}")
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
