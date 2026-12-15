"""Full dispersion of the most robust configuration from sections 1-4:
200 chains, F = 0, no gate, clean.  q in [-0.5, 0.5] nm^-1, 101 points,
both valleys, spin-coloured (colour = <s_z>, size = wall weight).

Outputs: dispersion_best_config.png / .npz
"""
import json
import pathlib
import sys
import time

import numpy as np
import pybinding as pb

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import blg_ribbon_model as blg
import optim_common as oc
from gpu_solver import GPUBatchSolver, mask_weights, spin_expectation

CFG = json.loads((HERE / "best_config.json").read_text())
N_CHAINS = CFG["n_chains"]
Q_MAX = CFG["q_max_nm-1"]
N_Q = CFG["n_q"]
E_MAX = CFG["e_max_eV"]
BATCH = 8
DEVICE = "cuda:0"
KINK_HALF = 3.0
EDGE_HALF = 2.0
PAIR_TOL = 2e-3
S_MIN, S_MAX = 3.0, 30.0

Q = np.linspace(-Q_MAX, Q_MAX, N_Q)


def lower_members(q, e, s, pk, pe, tol=PAIR_TOL):
    """Lowest member of every near-degenerate group at each q."""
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
    params["lam_sv"] = CFG["lambda_sv_meV"] * 1e-3
    params["lam_R"] = CFG["lambda_R_meV"] * 1e-3
    params["lam_int"] = CFG["lambda_int_meV"] * 1e-3
    lat = blg.build_lattice(params)
    shape = pb.primitive(1, N_CHAINS)
    sym = pb.translational_symmetry(a1=True, a2=False)
    model0 = pb.Model(lat, shape, sym)
    ymin, ymax = model0.system.y.min(), model0.system.y.max()
    y0 = 0.5 * (ymin + ymax)
    profile = blg.single_kink(CFG["mass_kink"]["delta0_eV"],
                              CFG["mass_kink"]["width_nm"], y0=y0)

    @pb.onsite_energy_modifier
    def mass(energy, y, sub_id):
        name = str(sub_id)
        d = profile(y)
        if name.startswith("A"):
            energy -= d / 2.0
        elif name.startswith("B"):
            energy += d / 2.0
        return energy

    @pb.onsite_energy_modifier
    def edge_mod(energy, y):
        edge = (y < ymin + CFG["edge_width_nm"]) | (y > ymax - CFG["edge_width_nm"])
        return energy + CFG["edge_potential_eV"] * edge

    model = pb.Model(lat, shape, sym, mass, edge_mod)
    names, y, layer, up = blg.site_data(model, lat)
    kink = np.abs(y - y0) < KINK_HALF
    edge = (y < ymin + EDGE_HALF) | (y > ymax - EDGE_HALF)

    gpu = GPUBatchSolver(model, batch_size=BATCH, devices=[DEVICE])
    dev = gpu.devices[0]
    import torch
    kink_t = torch.tensor(kink, device=dev)
    edge_t = torch.tensor(edge, device=dev)
    up_t = torch.tensor(up, device=dev)

    data = {}
    for tag, kc in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        q_all, e_all, s_all, pk_all, pe_all = [], [], [], [], []
        for chunk, evals, evecs in gpu.iter_batches(kc + Q):
            S = spin_expectation(evecs, up_t)
            P = mask_weights(evecs, kink_t)
            Pe = mask_weights(evecs, edge_t)
            E_np, S_np = evals.cpu().numpy(), S.cpu().numpy()
            P_np, Pe_np = P.cpu().numpy(), Pe.cpu().numpy()
            for bi, q in enumerate(chunk[:, 0] - kc):
                sel = np.abs(E_np[bi]) <= E_MAX
                q_all.append(np.full(sel.sum(), q))
                e_all.append(E_np[bi][sel])
                s_all.append(S_np[bi][sel])
                pk_all.append(P_np[bi][sel])
                pe_all.append(Pe_np[bi][sel])
        data[tag] = tuple(np.concatenate(a) for a in
                          (q_all, e_all, s_all, pk_all, pe_all))
        print(f"{tag}: {len(data[tag][0])} states, {time.time() - t0:.1f} s")

    np.savez(
        HERE / "dispersion_best_config.npz",
        q=Q, n_chains=N_CHAINS,
        **{f"{t}_{k}": data[t][j] for t in data
           for j, k in enumerate(("q", "E", "S", "Pkink", "Pedge"))},
        lam_sv=CFG["lambda_sv_meV"] * 1e-3, lam_R=CFG["lambda_R_meV"] * 1e-3,
        edge_potential=CFG["edge_potential_eV"],
        delta0=CFG["mass_kink"]["delta0_eV"], wall_width=CFG["mass_kink"]["width_nm"],
    )

    # -------------------------------------------------------------- figure
    plt.rcParams.update({
        "font.size": 9.5, "axes.labelsize": 10.5, "axes.titlesize": 10,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.linewidth": 0.8,
        "xtick.direction": "in", "ytick.direction": "in",
        "figure.dpi": 120, "savefig.dpi": 300,
    })
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True,
                             constrained_layout=True)
    for ax, (tag, title) in zip(axes, (("K", r"$K$ valley"),
                                      ("Kp", r"$K'$ valley"))):
        q, e, s, pk, pe = data[tag]
        qq, ee, ss, pp, pe2 = lower_members(q, e, s, pk, pe).T
        loc = np.clip((pp - 0.12) / 0.28, 0.0, 1.0)
        loc[pp < pe2] = 0.0
        sizes = S_MIN + (S_MAX - S_MIN) * loc
        sc = ax.scatter(qq, ee, c=ss, s=sizes, cmap="RdBu_r", vmin=-1, vmax=1,
                        linewidths=0.2, edgecolors="0.35", rasterized=True,
                        zorder=3)
        ax.axhline(0.0, color="0.6", lw=0.6)
        ax.axvline(0.0, color="0.75", lw=0.6, ls=":")
        ax.set_xlim(-Q_MAX, Q_MAX)
        ax.set_ylim(-E_MAX, E_MAX)
        ax.set_xlabel(r"$q$ (nm$^{-1}$)")
        ax.set_title(title)
    axes[0].set_ylabel("E (eV)")

    cbar = fig.colorbar(sc, ax=axes, fraction=0.025, pad=0.02,
                        ticks=[-1, -0.5, 0, 0.5, 1])
    cbar.set_label(r"$\langle s_z \rangle$")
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
    axes[0].legend(handles=handles, loc="lower right", frameon=False,
                   fontsize=8, labelspacing=1.0)
    fig.suptitle(
        f"Most robust configuration: {N_CHAINS} chains, no field, no gate; "
        r"colour = $\langle s_z\rangle$, size = wall weight", fontsize=10)
    fig.text(0.5, -0.02,
             rf"$\Delta_0$={CFG['mass_kink']['delta0_eV']:.2f} eV, "
             rf"$w$={CFG['mass_kink']['width_nm']:.1f} nm, "
             rf"$\lambda_{{SV}}$={CFG['lambda_sv_meV']:.1f} meV, "
             rf"$\lambda_R$={CFG['lambda_R_meV']:.1f} meV, "
             rf"$V_{{\rm edge}}$={CFG['edge_potential_eV']:.1f} eV; "
             f"{N_Q} q-points; " + r"$|E|\leq$" + f"{E_MAX:.2f} eV",
             ha="center", fontsize=8)
    fig.savefig(HERE / "dispersion_best_config.png", bbox_inches="tight")
    plt.close(fig)
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
