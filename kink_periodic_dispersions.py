"""
Periodic (torus) kink dispersions near K and K' at Delta0 = 0.1, 0.05, 0.025 eV.

The ribbon is made periodic in both lattice directions by building a
supercell lattice along a2 (100 chains) and using full translational
symmetry.  A single monotonic mass kink cannot be periodic: the wrap
around the ring connects Delta = -Delta0 to +Delta0, so the torus always
contains the smooth kink at y0 = L/2 and a sharp compensating wall at
the seam y = 0.  Both are legitimate walls of the periodic system; the
smooth kink's bound states are the ones we want.

For each Delta0 we scan a fine window around K and K' with the sparse
shift-and-invert solver and plot every state inside |E| <= 0.12 eV,
colored by <s_z>.

Outputs:
  blg_ribbon_kink_periodic_dispersions.png
  blg_ribbon_kink_periodic_dispersions_data.npz
"""

import pathlib
import time

import numpy as np
import pybinding as pb

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import blg_ribbon_model as blg

HERE = pathlib.Path(__file__).resolve().parent

N_CHAINS = 100
WALL_WIDTH = 0.15
DELTA0_VALUES = (0.10, 0.05, 0.025)
Q_MAX = 0.06          # nm^-1
N_Q = 121
E_MAX = 0.12          # eV, plotted window
N_STATES = 96


def build_torus(n_chains, delta0, wall_width=WALL_WIDTH, params=blg.PARAMS):
    """Supercell lattice periodic along a1 and a2 with a single kink."""
    prim = blg.build_lattice(params)
    a1, a2 = prim.vectors[0], prim.vectors[1]
    length = n_chains * a2[1]
    y0 = 0.5 * length
    lat = pb.Lattice(a1=a1, a2=n_chains * a2)
    id_to_name = {v.unique_id: k for k, v in prim.sublattices.items()}

    for m in range(n_chains):
        for name, sub in prim.sublattices.items():
            pos = np.array(sub.position) + m * np.array(a2)
            y = pos[1]
            delta = delta0 * np.tanh((y - y0) / wall_width)
            onsite = float(np.real(sub.energy[0, 0]))
            onsite += -delta / 2.0 if name.startswith("A") else delta / 2.0
            lat.add_sublattices((f"{name}_{m}", pos, onsite))

    for fam in prim.hoppings.values():
        val = fam.energy[0, 0]
        for term in fam.terms:
            fn = id_to_name[term.from_id]
            tn = id_to_name[term.to_id]
            n1 = int(term.relative_index[0])
            n2 = int(term.relative_index[1])
            for m in range(n_chains):
                t = m + n2
                q = t // n_chains
                m2 = t % n_chains
                lat.add_one_hopping(
                    [n1, q], f"{fn}_{m}", f"{tn}_{m2}", val
                )
    lat.min_neighbors = 1
    return lat, length, y0


def main():
    t0 = time.time()
    results = {}
    for delta0 in DELTA0_VALUES:
        lat, length, y0 = build_torus(N_CHAINS, delta0)
        model = pb.Model(lat, pb.translational_symmetry())
        names, y, layer, up = blg.site_data(model, lat)
        up = np.array([n.split("_")[0].endswith("u") for n in names])
        solver = blg.make_window_solver(model, sigma=0.0, n_states=N_STATES)
        k_center = 2.0 * np.pi / (3.0 * blg.A)
        qs = np.linspace(-Q_MAX, Q_MAX, N_Q)

        data_path = (
            HERE / f"blg_ribbon_kink_periodic_d_{delta0:.3f}_data.npz"
        )
        if data_path.exists():
            d = np.load(data_path)
            if (
                float(d["delta0"]) == delta0
                and int(d["n_chains"]) == N_CHAINS
            ):
                for tag, prefix in (("K", "K"), ("K'", "Kp")):
                    results[(delta0, tag)] = (
                        d[f"{prefix}_q"], d[f"{prefix}_E"], d[f"{prefix}_S"]
                    )
                print(f"Delta0={delta0:.3f}: loaded cached scan")
                continue

        for tag, k0 in (("K", k_center), ("K'", -k_center)):
            q_out, e_out, s_out = [], [], []
            for q in qs:
                solver.set_wave_vector([k0 + q, 0.0])
                E = solver.eigenvalues
                V = solver.eigenvectors
                for i in range(len(E)):
                    if abs(E[i]) <= E_MAX:
                        p = np.abs(V[:, i]) ** 2
                        q_out.append(q)
                        e_out.append(E[i])
                        s_out.append(p[up].sum() - p[~up].sum())
            results[(delta0, tag)] = (
                np.array(q_out), np.array(e_out), np.array(s_out)
            )
            print(f"Delta0={delta0:.3f} {tag}: {len(q_out)} points, "
                  f"{time.time() - t0:.1f} s")

        np.savez(
            data_path,
            q=qs,
            K_q=results[(delta0, "K")][0],
            K_E=results[(delta0, "K")][1],
            K_S=results[(delta0, "K")][2],
            Kp_q=results[(delta0, "K'")][0],
            Kp_E=results[(delta0, "K'")][1],
            Kp_S=results[(delta0, "K'")][2],
            delta0=delta0,
            n_chains=N_CHAINS,
            length=length,
            y0=y0,
        )

    # ------------------------------------------------------------------ plot
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.labelsize": 10.5,
            "axes.titlesize": 10.5,
            "legend.fontsize": 8,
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
        len(DELTA0_VALUES), 2, figsize=(10.6, 9.4), sharex=True,
        sharey=True, constrained_layout=True,
    )
    for row, delta0 in enumerate(DELTA0_VALUES):
        for col, tag in enumerate(("K", "K'")):
            ax = axes[row, col]
            d = np.load(
                HERE / f"blg_ribbon_kink_periodic_d_{delta0:.3f}_data.npz"
            )
            prefix = "Kp" if tag == "K'" else "K"
            q = d[f"{prefix}_q"]
            e = d[f"{prefix}_E"]
            s = d[f"{prefix}_S"]
            sc = ax.scatter(
                q, e, c=s, cmap="RdBu_r", vmin=-1.0, vmax=1.0,
                s=9.0, linewidths=0, rasterized=True,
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
        f"Periodic kink, {N_CHAINS} chains (torus): dispersion near "
        r"$K$ and $K'$", fontsize=12,
    )
    fig.text(
        0.5, -0.018,
        f"$w$={WALL_WIDTH:.2f} nm; shift-invert window $|E|\\leq"
        f"{E_MAX:.2f}$ eV; the torus contains the smooth kink at "
        r"$y_0=L/2$ and the compensating seam wall at $y=0$",
        ha="center", fontsize=7.8,
    )
    fig.savefig(
        HERE / "blg_ribbon_kink_periodic_dispersions.png",
        bbox_inches="tight",
    )
    plt.close(fig)
    print(f"saved {HERE / 'blg_ribbon_kink_periodic_dispersions.png'}")
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
