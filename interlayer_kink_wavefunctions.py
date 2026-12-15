"""
Wavefunctions of the relevant states of the final clean interlayer-kink
filter configuration (200 chains, GPU complex128):

  U0 = 0.29 eV (true global gap 0.2 eV), kink-antikink W = 8 nm, w = 1 nm,
  bottom lambda_SV = 10 meV, top exchange Delta_Z = 14.40 meV,
  armchair edge mass m_edge = -3.0 eV over 1 nm, V_edge = 0.4 eV.

Relevant states:
  * near-gap wall doublet at K: E = -75.57 meV (spin down) and
    -51.98 meV (spin up), splitting 23.59 meV;
  * near-gap wall doublet at K': degenerate at E = -63.35 meV
    (spin up / spin down), splitting 0.001 meV;
  * armchair edge state before edge mass (m_edge = 0, K, +75.23 meV)
    shown for comparison (pushed out of the gap by m_edge = -3 eV).

Outputs:
  interlayer_kink_wavefunctions.png
  interlayer_kink_wavefunction_layers.png
  interlayer_kink_wavefunctions_data.npz
"""

import json
import pathlib
import sys
import time

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blg_ribbon_model as blg
import optim_common as oc
import layered_model as lm
import interlayer_kink_model as ikm
from gpu_solver import GPUBatchSolver

HERE = pathlib.Path(__file__).resolve().parent
DEVICE = "cuda:1"
N = 200
U0 = 0.29
LSV = 10.0
W = 8.0
WW = 1.0
DZ = 14.40
EDGE_MASS = -3.0
EDGE_WIDTH = 1.0
EDGE_POT = 0.4


def build(edge_mass=EDGE_MASS):
    return ikm.build_model(LSV, W=W, w=WW, dz_mev=DZ, edge_pot=EDGE_POT,
                           n=N, U0=U0, edge_mass=edge_mass,
                           edge_width=EDGE_WIDTH)


def solve(model, lat, y0):
    names, y, layer, up = blg.site_data(model, lat)
    top = np.array(layer, dtype=bool)
    wall = ((np.abs(y - (y0 - W / 2)) < 3.0)
            | (np.abs(y - (y0 + W / 2)) < 3.0))
    edge2 = (y < y.min() + 2.0) | (y > y.max() - 2.0)
    edge5 = (y < y.min() + 5.0) | (y > y.max() - 5.0)
    gpu = GPUBatchSolver(model, batch_size=1, devices=[DEVICE])
    out = {}
    for tag, k in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        for chunk, ev, evec in gpu.iter_batches([k]):
            E = ev[0].cpu().numpy()
            V = evec[0].cpu().numpy()
        a2 = np.abs(V) ** 2
        out[tag] = dict(
            E=E, V=V,
            S=a2[up].sum(axis=0) - a2[~up].sum(axis=0),
            Pk=a2[wall].sum(axis=0),
            Pe=a2[edge2].sum(axis=0),
            Pe5=a2[edge5].sum(axis=0),
            Ptop=a2[top].sum(axis=0),
        )
    return out, names, y, top, up


def near_gap_doublet(st):
    sel = np.abs(st["E"]) <= 0.2
    rec = dict(E=st["E"][sel], S=st["S"][sel], Pkink=st["Pk"][sel],
               Pedge=st["Pe"][sel], Ptop=st["Ptop"][sel])
    pair = lm.select_wall_doublet(rec, p_min=0.5, max_split=0.035,
                                  e_max=0.2)
    idsel = np.where(sel)[0]
    return idsel[pair["i_lo"]], idsel[pair["i_hi"]], pair


def y_profile(weights, y, mask, bins):
    h, _ = np.histogram(y[mask], bins=bins, weights=weights[mask])
    return h / np.diff(bins)


def map_points(weights, y, x, top, ylo, yhi, xlo, xhi, a1x):
    m = (y > ylo) & (y < yhi)
    xs, ys, ws, ts = x[m], y[m], weights[m], top[m]
    n1lo = int(np.ceil((xlo - xs.max()) / a1x))
    n1hi = int(np.floor((xhi - xs.min()) / a1x))
    parts = []
    for n1 in range(n1lo, n1hi + 1):
        xd = xs + n1 * a1x
        s = (xd >= xlo) & (xd <= xhi)
        parts.append((xd[s], ys[s], ws[s], ts[s]))
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(4))


def main():
    t0 = time.time()
    # ------------------------------------------------- final model
    model, lat, y0 = build(EDGE_MASS)
    st, names, y, top, up = solve(model, lat, y0)
    x = model.system.x
    a1x = float(lat.vectors[0][0])
    ymin, ymax = float(y.min()), float(y.max())

    states = {}
    for tag in ("K", "Kp"):
        i_lo, i_hi, pair = near_gap_doublet(st[tag])
        states[tag] = (i_lo, i_hi, pair)
        for lab, j in (("lo", i_lo), ("hi", i_hi)):
            print(f"{tag} {lab}: E={st[tag]['E'][j]*1e3:+.3f} meV "
                  f"S={st[tag]['S'][j]:+.3f} Pk={st[tag]['Pk'][j]:.3f} "
                  f"Pe={st[tag]['Pe'][j]:.4f} Ptop={st[tag]['Ptop'][j]:.2f}")

    # ------------------------------------- model without edge mass: edge state
    model0, lat0, y00 = build(0.0)
    st0, names0, y0v, top0, up0 = solve(model0, lat0, y00)
    E0, Pk0, Pe50 = st0["K"]["E"], st0["K"]["Pk"], st0["K"]["Pe5"]
    cand = np.where((np.abs(E0) < 0.15) & (Pk0 < 0.3) & (Pe50 > 0.3))[0]
    j_edge = int(cand[np.argmax(Pe50[cand])])
    print(f"edge state (m_edge=0, K): E={E0[j_edge]*1e3:+.3f} meV "
          f"S={st0['K']['S'][j_edge]:+.2f} Pk={Pk0[j_edge]:.3f} "
          f"Pe2={st0['K']['Pe'][j_edge]:.3f} Pe5={Pe50[j_edge]:.3f}")
    # where do the edge states go with m_edge = -3?
    Ef, Pe5f, Pkf = st["K"]["E"], st["K"]["Pe5"], st["K"]["Pk"]
    cand_f = np.where((Pe5f > 0.3) & (Pkf < 0.3))[0]
    order = cand_f[np.argsort(np.abs(Ef[cand_f]))][:8]
    print("edge-localized states in final model (K, |E| closest to 0):")
    for j in order:
        print(f"  E={Ef[j]*1e3:+.1f} meV Pe5={Pe5f[j]:.2f} S={st['K']['S'][j]:+.2f}")
    data_dict = dict(
        y=y, x=x, top=top, y0=y0,
        E_K=st["K"]["E"], S_K=st["K"]["S"], Pk_K=st["K"]["Pk"],
        Ptop_K=st["K"]["Ptop"],
        E_Kp=st["Kp"]["E"], S_Kp=st["Kp"]["S"], Pk_Kp=st["Kp"]["Pk"],
        Ptop_Kp=st["Kp"]["Ptop"],
        K_lo=st["K"]["V"][:, states["K"][0]],
        K_hi=st["K"]["V"][:, states["K"][1]],
        Kp_lo=st["Kp"]["V"][:, states["Kp"][0]],
        Kp_hi=st["Kp"]["V"][:, states["Kp"][1]],
        E_edge=E0[j_edge],
        edge_state=st0["K"]["V"][:, j_edge],
    )

    # ---------------------------------------------------------- profiles
    nbins = 201
    bins = np.linspace(ymin - 0.05, ymax + 0.05, nbins + 1)
    yc = 0.5 * (bins[1:] + bins[:-1])

    def smooth(a):
        return gaussian_filter1d(a, 1.5, mode="nearest")
    w_lo = np.abs(st["K"]["V"][:, states["K"][0]]) ** 2
    w_hi = np.abs(st["K"]["V"][:, states["K"][1]]) ** 2
    wp_lo = np.abs(st["Kp"]["V"][:, states["Kp"][0]]) ** 2
    wp_hi = np.abs(st["Kp"]["V"][:, states["Kp"][1]]) ** 2
    we = np.abs(st0["K"]["V"][:, j_edge]) ** 2

    prof = {}
    for key, w in (("K_lo", w_lo), ("K_hi", w_hi), ("Kp_lo", wp_lo),
                   ("Kp_hi", wp_hi), ("edge", we)):
        prof[key] = dict(
            total=smooth(y_profile(w, y, np.ones_like(top), bins)),
            top=smooth(y_profile(w, y, top, bins)),
            bot=smooth(y_profile(w, y, ~top, bins)),
        )
    data_dict.update({f"prof_{k}_{p}": v for k, d in prof.items()
                      for p, v in d.items()})
    np.savez(HERE / "interlayer_kink_wavefunctions_data.npz", yc=yc,
             **data_dict)

    # ---------------------------------------------------------- plotting
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    blue, red = "tab:blue", "tab:red"
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.6),
                             constrained_layout=True)

    # (a) K valley
    ax = axes[0, 0]
    for key, col, lab in (
        ("K_lo", blue, f"spin down, E={st['K']['E'][states['K'][0]]*1e3:+.2f} meV"),
        ("K_hi", red, f"spin up, E={st['K']['E'][states['K'][1]]*1e3:+.2f} meV"),
    ):
        ax.plot(yc, prof[key]["total"], color=col, lw=1.8, label=lab)
    ax.fill_between(yc, 0, prof["K_lo"]["total"], color=blue, alpha=0.12)
    ax.fill_between(yc, 0, prof["K_hi"]["total"], color=red, alpha=0.12)
    for yw in (y0 - W / 2, y0 + W / 2):
        ax.axvline(yw, color="0.5", lw=0.8, ls=":")
    for ye in (ymin + 1.0, ymax - 1.0):
        ax.axvline(ye, color="0.6", lw=0.8, ls="--")
    ax.set_xlim(ymin, ymax)
    ax.set_xlabel("y (nm)")
    ax.set_ylabel(r"$|\psi(y)|^2$ (nm$^{-1}$)")
    ax.set_title(r"(a) K valley: near-gap wall doublet ($\Delta_s$=23.59 meV)")
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.set_ylim(0, 1.12 * max(prof["K_lo"]["total"].max(),
                               prof["K_hi"]["total"].max()))

    # (b) K' valley
    ax = axes[0, 1]
    for key, col, ls, lab in (
        ("Kp_lo", red, "-", f"spin up, E={st['Kp']['E'][states['Kp'][0]]*1e3:+.2f} meV"),
        ("Kp_hi", blue, "--", f"spin down, E={st['Kp']['E'][states['Kp'][1]]*1e3:+.2f} meV"),
    ):
        ax.plot(yc, prof[key]["total"], color=col, lw=1.8, ls=ls, label=lab)
    ax.fill_between(yc, 0, prof["Kp_lo"]["total"], color=red, alpha=0.12)
    for yw in (y0 - W / 2, y0 + W / 2):
        ax.axvline(yw, color="0.5", lw=0.8, ls=":")
    for ye in (ymin + 1.0, ymax - 1.0):
        ax.axvline(ye, color="0.6", lw=0.8, ls="--")
    ax.set_xlim(ymin, ymax)
    ax.set_xlabel("y (nm)")
    ax.set_ylabel(r"$|\psi(y)|^2$ (nm$^{-1}$)")
    ax.set_title(r"(b) K$'$ valley: degenerate wall doublet ($\Delta_s$=0.001 meV)")
    ax.legend(fontsize=8, frameon=False, loc="upper right")

    # 2D maps
    ylo, yhi = y0 - 8.0, y0 + 8.0
    xlo, xhi = 0.0, 3.0

    def draw_map(ax, weights, title):
        X, Y, Wt, Tp = map_points(weights, y, x, top, ylo, yhi, xlo, xhi,
                                  a1x)
        vmax = Wt.max()
        norm = LogNorm(vmin=max(vmax * 2e-3, 1e-12), vmax=vmax)
        order = np.argsort(Wt)       # draw bright sites last (on top)
        sc = ax.scatter(Y[order], X[order], c=Wt[order], s=18, marker="o",
                        cmap="inferno", norm=norm, linewidths=0.15,
                        edgecolors="0.25", rasterized=False, zorder=3)
        for yw in (y0 - W / 2, y0 + W / 2):
            ax.axvline(yw, color="0.35", lw=0.8, ls=":")
        ax.set_xlim(ylo, yhi)
        ax.set_ylim(xlo, xhi)
        ax.set_aspect("equal")
        ax.set_xlabel("y (nm, armchair width)")
        ax.set_ylabel("x (nm, periodic)")
        ax.set_title(title)
        return sc

    sc = draw_map(
        axes[1, 0], w_lo,
        r"(c) K spin-down state (E="
        f"{st['K']['E'][states['K'][0]]*1e3:+.2f} meV) on the lattice")
    fig.colorbar(sc, ax=axes[1, 0], fraction=0.025, pad=0.02,
                 label=r"$|\psi_i|^2$")
    sc = draw_map(
        axes[1, 1], wp_lo,
        r"(d) K$'$ spin-up state (E="
        f"{st['Kp']['E'][states['Kp'][0]]*1e3:+.2f} meV) on the lattice")
    fig.colorbar(sc, ax=axes[1, 1], fraction=0.025, pad=0.02,
                 label=r"$|\psi_i|^2$")
    fig.suptitle(
        "Interlayer-potential kink-antikink filter (200 chains): "
        "near-gap wall doublet wavefunctions", fontsize=11)
    fig.savefig(HERE / "interlayer_kink_wavefunctions.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print("saved interlayer_kink_wavefunctions.png")

    # ------------------------------------------------- figure 2: layers + edge
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4),
                             constrained_layout=True)
    ax = axes[0]
    ax.plot(yc, prof["K_lo"]["top"], color="tab:orange", lw=1.6,
            label=f"top layer (K↓, {st['K']['Ptop'][states['K'][0]]:.2f})")
    ax.plot(yc, prof["K_lo"]["bot"], color="tab:blue", lw=1.6,
            label=f"bottom layer (K↓, {1-st['K']['Ptop'][states['K'][0]]:.2f})")
    ax.plot(yc, prof["Kp_lo"]["top"], color="tab:orange", lw=1.1, ls="--",
            label=f"top layer (K′↑, {st['Kp']['Ptop'][states['Kp'][0]]:.2f})")
    ax.plot(yc, prof["Kp_lo"]["bot"], color="tab:blue", lw=1.1, ls="--",
            label=f"bottom layer (K′↑, {1-st['Kp']['Ptop'][states['Kp'][0]]:.2f})")
    for yw in (y0 - W / 2, y0 + W / 2):
        ax.axvline(yw, color="0.5", lw=0.8, ls=":")
    ax.set_xlim(ymin, ymax)
    ax.set_xlabel("y (nm)")
    ax.set_ylabel(r"layer-resolved $|\psi(y)|^2$ (nm$^{-1}$)")
    ax.set_title("(a) layer-resolved wall-state density")
    ax.legend(fontsize=7, frameon=False)

    ax = axes[1]
    ax.semilogy(yc, prof["K_lo"]["total"], color="tab:blue", lw=1.6,
                label=f"wall K↓ (E={st['K']['E'][states['K'][0]]*1e3:+.2f} meV)")
    ax.semilogy(yc, prof["edge"]["total"], color="tab:green", lw=1.6,
                label=f"edge state, m=0 (E={E0[j_edge]*1e3:+.2f} meV)")
    for yw in (y0 - W / 2, y0 + W / 2):
        ax.axvline(yw, color="0.5", lw=0.8, ls=":")
    for ye in (ymin + 1.0, ymax - 1.0):
        ax.axvline(ye, color="0.6", lw=0.8, ls="--")
    ax.set_xlim(ymin, ymax)
    ax.set_ylim(1e-5, None)
    ax.set_xlabel("y (nm)")
    ax.set_ylabel(r"$|\psi(y)|^2$ (nm$^{-1}$)")
    ax.set_title("(b) wall state vs armchair edge state")
    ax.legend(fontsize=7, frameon=False)

    ax = axes[2]
    X, Y, Wt, Tp = map_points(we, y0v, model0.system.x, top0,
                              ymax - 8.5, ymax + 0.3, 0.0, 2.5, a1x)
    vmax = Wt.max()
    norm = LogNorm(vmin=max(vmax * 4e-3, 1e-12), vmax=vmax)
    ord_w = np.argsort(Wt)
    sc = ax.scatter(Y[ord_w], X[ord_w], c=Wt[ord_w], s=18, marker="o",
                    cmap="inferno", norm=norm, linewidths=0.15,
                    edgecolors="0.25", rasterized=False)
    ax.set_xlim(ymax - 8.5, ymax + 0.3)
    ax.set_ylim(0.0, 2.5)
    ax.set_aspect("equal")
    ax.set_xlabel("y (nm)")
    ax.set_ylabel("x (nm)")
    ax.set_title("(c) edge state (m=0) near right edge")
    fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.02,
                 label=r"$|\psi_i|^2$")
    fig.suptitle(
        "Layers and armchair edge state of the interlayer-potential kink "
        "filter; with m_edge = -3 eV the edge states leave the gap",
        fontsize=10.5)
    fig.savefig(HERE / "interlayer_kink_wavefunction_layers.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print("saved interlayer_kink_wavefunction_layers.png")
    print(f"done in {time.time()-t0:.0f} s")

    summary = dict(
        U0=U0, W=W, w=WW, lsv_mev=LSV, dz_mev=DZ,
        edge_mass=EDGE_MASS, edge_width=EDGE_WIDTH,
        K_lo_meV=float(st["K"]["E"][states["K"][0]] * 1e3),
        K_hi_meV=float(st["K"]["E"][states["K"][1]] * 1e3),
        Kp_lo_meV=float(st["Kp"]["E"][states["Kp"][0]] * 1e3),
        Kp_hi_meV=float(st["Kp"]["E"][states["Kp"][1]] * 1e3),
        K_ds_meV=float((st["K"]["E"][states["K"][1]]
                        - st["K"]["E"][states["K"][0]]) * 1e3),
        Kp_ds_meV=float(abs(st["Kp"]["E"][states["Kp"][1]]
                            - st["Kp"]["E"][states["Kp"][0]]) * 1e3),
        edge_state_m0_meV=float(E0[j_edge] * 1e3),
        edge_states_final_meV=[float(Ef[j] * 1e3)
                               for j in order],
    )
    (HERE / "interlayer_kink_wavefunctions_metrics.json").write_text(
        json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
