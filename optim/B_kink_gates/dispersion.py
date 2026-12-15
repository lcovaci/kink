"""Full dispersion of the two best kink-gate configurations.

For each best configuration and each valley (K, K') the band structure is
computed on q in [-0.5, 0.5] nm^-1 (101 points, k = K^((')) + q) with the
batched double-precision GPU solver.  States are coloured by <s_z> and
sized by the wall weight.

Outputs (in this directory):
  dispersion_best_data.npz
  dispersion_best.png
"""
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np

import common as C
import optim_common as oc

Q_MAX = 0.5
N_Q = 101
E_MAX = 0.15
BATCH = 8
WALL_MIN = 0.10   # plotting threshold on the wall weight


def collect(cfg):
    qs = np.linspace(-Q_MAX, Q_MAX, N_Q)
    out = {}
    for tag, k0 in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        recs = C.run_config(cfg, k0 + qs, e_max=E_MAX, batch=BATCH)
        q_all, e_all, s_all, pk_all, pe_all = [], [], [], [], []
        for q, rec in zip(qs, recs):
            n = len(rec["E"])
            q_all.append(np.full(n, q))
            e_all.append(rec["E"])
            s_all.append(rec["S"])
            pk_all.append(rec["Pkink"])
            pe_all.append(rec["Pedge"])
        out[tag] = tuple(np.concatenate(a) for a in
                         (q_all, e_all, s_all, pk_all, pe_all))
    return out


def main():
    t0 = time.time()
    best = json.loads((HERE / "best_configs.json").read_text())

    data, meta = {}, {}
    for i, b in enumerate(best):
        cfg = C.base_config(**{k: b[k] for k in (
            "n_chains", "w", "V_edge", "edge_width", "V_gate", "dV",
            "mode", "F")})
        print(f"[{i}] {C.config_id(cfg)}")
        res = collect(cfg)
        meta[i] = b
        for tag, arr in res.items():
            for name, a in zip(("q", "E", "S", "Pkink", "Pedge"), arr):
                data[f"C{i}_{tag}_{name}"] = a
        print(f"    done, {time.time()-t0:.0f} s")

    np.savez(
        HERE / "dispersion_best_data.npz",
        configs=json.dumps(best),
        q_grid=np.linspace(-Q_MAX, Q_MAX, N_Q),
        **data,
    )

    # ------------------------------------------------------------- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.size": 9.5, "axes.labelsize": 10.5, "axes.titlesize": 9.5,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.linewidth": 0.8, "xtick.direction": "in",
        "ytick.direction": "in", "figure.dpi": 120, "savefig.dpi": 300,
    })
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 8.0), sharex=True,
                             sharey=True, constrained_layout=True)
    S_MIN, S_MAX = 3.0, 30.0
    sc = None
    for row in range(2):
        for col, tag in enumerate(("K", "K'")):
            ax = axes[row, col]
            q = data[f"C{row}_{'K' if col == 0 else 'Kp'}_q"]
            e = data[f"C{row}_{'K' if col == 0 else 'Kp'}_E"]
            s = data[f"C{row}_{'K' if col == 0 else 'Kp'}_S"]
            pk = data[f"C{row}_{'K' if col == 0 else 'Kp'}_Pkink"]
            m = pk >= WALL_MIN
            loc = np.clip((pk[m] - WALL_MIN) / (0.5 - WALL_MIN), 0, 1)
            sizes = S_MIN + (S_MAX - S_MIN) * loc
            sc = ax.scatter(q[m], e[m], c=s[m], s=sizes, cmap="RdBu_r",
                            vmin=-1, vmax=1, linewidths=0.2,
                            edgecolors="0.35", rasterized=True, zorder=3)
            ax.axhline(0, color="0.6", lw=0.6)
            ax.axvline(0, color="0.75", lw=0.6, ls=":")
            ax.set_xlim(-Q_MAX, Q_MAX)
            ax.set_ylim(-E_MAX, E_MAX)
            if row == 1:
                ax.set_xlabel(r"$q$ (nm$^{-1}$)")
            if col == 0:
                ax.set_ylabel("E (eV)")
            b = meta[row]
            ax.set_title(
                f"{'K' if col == 0 else 'K′'}: V$_g$={b['V_gate']:.0f} meV, "
                f"$\\Delta V$={b['dV']:.0f} meV ({b['mode']}), "
                f"w={b['w']:g} nm")

    cbar = fig.colorbar(sc, ax=axes, fraction=0.025, pad=0.02,
                        ticks=[-1, -0.5, 0, 0.5, 1])
    cbar.set_label(r"$\langle s_z \rangle$")
    cbar.ax.set_yticklabels([r"$-1$", r"$-0.5$", r"$0$", r"$0.5$", r"$1$"])

    handles = [
        Line2D([], [], marker="o", ls="", markerfacecolor="0.6",
               markeredgecolor="0.35", markersize=np.sqrt(S_MIN),
               label=f"wall weight {WALL_MIN:.2f}"),
        Line2D([], [], marker="o", ls="", markerfacecolor="0.6",
               markeredgecolor="0.35", markersize=np.sqrt(0.5 * S_MAX),
               label="wall weight 0.30"),
        Line2D([], [], marker="o", ls="", markerfacecolor="0.6",
               markeredgecolor="0.35", markersize=np.sqrt(S_MAX),
               label="wall weight ≥0.50"),
    ]
    axes[0, 0].legend(handles=handles, loc="upper left", frameon=False,
                     fontsize=8, labelspacing=1.0)

    fig.suptitle(
        "Kink dispersions of the two best configurations "
        r"($\Delta_0$=0.1 eV, $\lambda_{SV}$=0.5 meV, $\lambda_R$=0.1 meV)",
        fontsize=10.0,
    )
    fig.text(
        0.5, -0.01,
        "colour = $\\langle s_z\\rangle$, size = wall weight; "
        f"V$_{{edge}}$=0.4 eV, {N_Q} q-points, |E|≤{E_MAX:.2f} eV; "
        "batched double-precision GPU solver",
        ha="center", fontsize=8,
    )
    fig.savefig(HERE / "dispersion_best.png", bbox_inches="tight")
    plt.close(fig)
    print(f"saved dispersion_best.png, total {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
