"""
Same simulation parameters as the final clean interlayer-kink filter,
but with the overall ribbon width doubled:

  200 chains (42.7 nm)  ->  400 chains (85.3 nm, 3200 sites)

Unchanged parameters:
  U0 = 0.29 eV (true global gap 0.2 eV), kink-antikink W = 8 nm, w = 1 nm,
  bottom lambda_SV = 10 meV, lambda_R = 0, lambda_int = 0.02 meV,
  top-layer exchange Delta_Z = 14.40 meV,
  armchair-edge staggered mass m_edge = -3.0 eV over 1 nm,
  V_edge = 0.4 eV.

GPU: batched complex128 solver (GTX 1080), 61 q-points per valley.
Outputs:
  interlayer_kink_400chains_metrics.json
  interlayer_kink_400chains_dispersion_data.npz
  interlayer_kink_400chains_dispersion.png
  interlayer_kink_400chains_wavefunctions.png / _data.npz
"""

import json
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blg_ribbon_model as blg
import optim_common as oc
import layered_model as lm
import interlayer_kink_model as ikm
from gpu_solver import GPUBatchSolver, mask_weights, spin_expectation

HERE = pathlib.Path(__file__).resolve().parent
DEVICE = "cuda:1"

N_CHAINS = 400
U0 = 0.29
LSV = 10.0
W = 8.0
WW = 1.0
DZ = 14.40
EDGE_MASS = -3.0
EDGE_WIDTH = 1.0
EDGE_POT = 0.4
VMIN = -0.08907
CMAX = 0.11124
E_MAX = 0.20
Q_MAX = 0.4
N_Q = 61
BATCH = 2


def main():
    t0 = time.time()
    model, lat, y0 = ikm.build_model(
        LSV, W=W, w=WW, dz_mev=DZ, edge_pot=EDGE_POT, n=N_CHAINS,
        U0=U0, edge_mass=EDGE_MASS, edge_width=EDGE_WIDTH,
    )
    names, y, layer, up = blg.site_data(model, lat)
    top = np.array(layer, dtype=bool)
    wall = ((np.abs(y - (y0 - W / 2)) < 3.0)
            | (np.abs(y - (y0 + W / 2)) < 3.0))
    edge2 = (y < y.min() + 2.0) | (y > y.max() - 2.0)
    edge5 = (y < y.min() + 5.0) | (y > y.max() - 5.0)
    print(f"400 chains: {len(y)} sites, y = {y.min():.2f} .. "
          f"{y.max():.2f} nm (width {y.max()-y.min():.1f} nm), y0={y0:.2f}")

    # ------------------------------------------------ metrics at q=0
    metrics = dict(n_chains=N_CHAINS, n_sites=int(len(y)),
                   width_nm=float(y.max() - y.min()),
                   U0=U0, W=W, w=WW, lsv_mev=LSV, dz_mev=DZ,
                   edge_mass=EDGE_MASS, edge_width=EDGE_WIDTH)
    for tag, k in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        rec = oc.analyze(
            model, lat, [k], device=DEVICE, batch=2, e_max=E_MAX,
            kink_half=3.0, edge_half=2.0, y0=y0,
            kink_centers=[y0 - W / 2, y0 + W / 2],
            extra_masks={"Ptop": top},
        )[0]
        pair = lm.select_wall_doublet(rec, p_min=0.5, max_split=0.035,
                                      e_max=E_MAX)
        metrics[f"ds_{tag}_meV"] = pair["ds"] * 1e3
        metrics[f"centroid_{tag}_meV"] = pair["centroid"] * 1e3
        metrics[f"purity_{tag}"] = pair["purity"]
        metrics[f"Pkink_{tag}"] = pair["Pkink"]
        metrics[f"Pedge_{tag}"] = pair["Pedge"]
        metrics[f"wtop_{tag}"] = pair["Ptop"]
        metrics[f"E_lo_{tag}_meV"] = pair["E_lo"] * 1e3
        metrics[f"E_hi_{tag}_meV"] = pair["E_hi"] * 1e3
    metrics["centroid_split_meV"] = abs(metrics["centroid_K_meV"]
                                        - metrics["centroid_Kp_meV"])
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    (HERE / "interlayer_kink_400chains_metrics.json").write_text(
        json.dumps(metrics, indent=1))

    # ------------------------------------------------ wavefunctions at q=0
    gpu1 = GPUBatchSolver(model, batch_size=1, devices=[DEVICE])
    out_wf = {}
    for tag, k in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        for chunk, ev, evec in gpu1.iter_batches([k]):
            E = ev[0].cpu().numpy()
            V = evec[0].cpu().numpy()
        a2 = np.abs(V) ** 2
        S = a2[up].sum(axis=0) - a2[~up].sum(axis=0)
        Pk = a2[wall].sum(axis=0)
        Pe = a2[edge2].sum(axis=0)
        Ptop = a2[top].sum(axis=0)
        sel = np.abs(E) <= E_MAX
        rec = dict(E=E[sel], S=S[sel], Pkink=Pk[sel], Pedge=Pe[sel],
                   Ptop=Ptop[sel])
        pair = lm.select_wall_doublet(rec, p_min=0.5, max_split=0.035,
                                      e_max=E_MAX)
        idsel = np.where(sel)[0]
        j_lo, j_hi = idsel[pair["i_lo"]], idsel[pair["i_hi"]]
        out_wf[tag] = dict(E=E, S=S, Pk=Pk, Ptop=Ptop,
                           V_lo=V[:, j_lo], V_hi=V[:, j_hi],
                           E_lo=E[j_lo], E_hi=E[j_hi],
                           S_lo=S[j_lo], S_hi=S[j_hi])
    print(f"q=0 wavefunctions done {time.time()-t0:.0f} s")

    nbins = 401
    bins = np.linspace(y.min() - 0.05, y.max() + 0.05, nbins + 1)
    yc = 0.5 * (bins[1:] + bins[:-1])

    def profile(w, mask=None):
        if mask is None:
            h, _ = np.histogram(y, bins=bins, weights=w)
        else:
            h, _ = np.histogram(y[mask], bins=bins, weights=w[mask])
        return h / np.diff(bins)

    from scipy.ndimage import gaussian_filter1d
    wf_prof = {}
    for tag in ("K", "Kp"):
        for lab in ("lo", "hi"):
            w = np.abs(out_wf[tag][f"V_{lab}"]) ** 2
            wf_prof[(tag, lab, "total")] = gaussian_filter1d(
                profile(w), 2.0, mode="nearest")
            wf_prof[(tag, lab, "top")] = gaussian_filter1d(
                profile(w, top), 2.0, mode="nearest")
            wf_prof[(tag, lab, "bot")] = gaussian_filter1d(
                profile(w, ~top), 2.0, mode="nearest")
    save_wf = dict(yc=yc, y=y, top=top,
                   **{f"{t}_{l}_{k}": v for (t, l, k), v in wf_prof.items()},
                   **{f"E_{t}_{l}": out_wf[t][f"E_{l}"]
                      for t in ("K", "Kp") for l in ("lo", "hi")},
                   **{f"S_{t}_{l}": out_wf[t][f"S_{l}"]
                      for t in ("K", "Kp") for l in ("lo", "hi")})
    np.savez(HERE / "interlayer_kink_400chains_wavefunctions_data.npz",
             **save_wf)

    # ------------------------------------------------ dispersion
    qs = np.linspace(-Q_MAX, Q_MAX, N_Q)
    data = {}
    gpu = GPUBatchSolver(model, batch_size=BATCH, devices=[DEVICE])
    masks = {}
    for tag, kc in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        q_all, e_all, s_all, pk_all, pe_all, pe5_all = [], [], [], [], [], []
        dev = gpu.devices[0]
        up_t = torch.tensor(up, device=dev)
        wall_t = torch.tensor(wall, device=dev)
        edge_t = torch.tensor(edge2, device=dev)
        edge5_t = torch.tensor(edge5, device=dev)
        for chunk, evals, evecs in gpu.iter_batches(kc + qs):
            S = spin_expectation(evecs, up_t)
            P = mask_weights(evecs, wall_t)
            Pe = mask_weights(evecs, edge_t)
            Pe5 = mask_weights(evecs, edge5_t)
            E_np = evals.cpu().numpy()
            S_np = S.cpu().numpy()
            P_np = P.cpu().numpy()
            Pe_np = Pe.cpu().numpy()
            Pe5_np = Pe5.cpu().numpy()
            for bi, q in enumerate(chunk[:, 0] - kc):
                sel = np.abs(E_np[bi]) <= E_MAX
                q_all.append(np.full(sel.sum(), q))
                e_all.append(E_np[bi][sel])
                s_all.append(S_np[bi][sel])
                pk_all.append(P_np[bi][sel])
                pe_all.append(Pe_np[bi][sel])
                pe5_all.append(Pe5_np[bi][sel])
        data[f"{tag}_q"] = np.concatenate(q_all)
        data[f"{tag}_E"] = np.concatenate(e_all)
        data[f"{tag}_S"] = np.concatenate(s_all)
        data[f"{tag}_Pkink"] = np.concatenate(pk_all)
        data[f"{tag}_Pedge"] = np.concatenate(pe_all)
        data[f"{tag}_Pedge5"] = np.concatenate(pe5_all)
        print(f"{tag}: {len(data[tag+'_q'])} states in window, "
              f"{time.time()-t0:.0f} s")
    np.savez(HERE / "interlayer_kink_400chains_dispersion_data.npz",
             q=qs, **data)

    # counts in the true gap
    for tag in ("K", "Kp"):
        E = data[f"{tag}_E"]
        Pk = data[f"{tag}_Pkink"]
        Pe5 = data[f"{tag}_Pedge5"]
        ing = (E > VMIN) & (E < CMAX)
        metrics[f"n_wall_in_gap_{tag}"] = int((ing & (Pk > 0.5)).sum())
        metrics[f"n_nonwall_in_gap_{tag}"] = int((ing & (Pk < 0.3)).sum())
        metrics[f"n_edge_in_gap_{tag}"] = int(
            (ing & (Pe5 > 0.5) & (Pk < 0.3)).sum())
        print(f"{tag}: gap states wall={metrics[f'n_wall_in_gap_{tag}']}, "
              f"nonwall={metrics[f'n_nonwall_in_gap_{tag}']}, "
              f"edge5={metrics[f'n_edge_in_gap_{tag}']}")
    (HERE / "interlayer_kink_400chains_metrics.json").write_text(
        json.dumps(metrics, indent=1))

    # ------------------------------------------------ plots
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.8), sharey=True,
                             constrained_layout=True)
    for ax, tag, title in ((axes[0], "K", "K valley"),
                           (axes[1], "Kp", r"K$'$ valley")):
        q = data[f"{tag}_q"]
        E = data[f"{tag}_E"]
        S = data[f"{tag}_S"]
        Pk = data[f"{tag}_Pkink"]
        wallm = Pk > 0.3
        ax.scatter(q[~wallm], E[~wallm], s=1.2, color="0.75", alpha=0.5,
                   linewidths=0, rasterized=True, zorder=1,
                   label="edge / bulk")
        loc = np.clip((Pk[wallm] - 0.3) / 0.4, 0, 1)
        sc = ax.scatter(q[wallm], E[wallm], c=S[wallm], s=4 + 26 * loc,
                        cmap="RdBu_r", vmin=-1, vmax=1, linewidths=0.15,
                        edgecolors="0.35", rasterized=True, zorder=3)
        ax.axhline(0, color="0.6", lw=0.6)
        ax.axhline(VMIN, color="0.4", lw=0.7, ls="--")
        ax.axhline(CMAX, color="0.4", lw=0.7, ls="--")
        ax.axvline(0, color="0.75", lw=0.6, ls=":")
        ax.set_xlim(-Q_MAX, Q_MAX)
        ax.set_ylim(-E_MAX, E_MAX)
        ax.set_xlabel(r"$q$ (nm$^{-1}$)")
        ax.set_title(title)
    axes[0].set_ylabel("E (eV)")
    axes[0].legend(loc="upper left", fontsize=7.5, frameon=False)
    fig.colorbar(sc, ax=axes, fraction=0.03, pad=0.02,
                 label=r"$\langle s_z \rangle$")
    fig.suptitle(
        r"400 chains (85.3 nm, 3200 sites): interlayer-potential "
        r"kink-antikink, true gap 0.2 eV (dashed), edge mass $m$=-3 eV "
        r"$\Delta_Z$=14.4 meV, $\lambda_{SV}$=10 meV", fontsize=9.3)
    fig.savefig(HERE / "interlayer_kink_400chains_dispersion.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print("saved interlayer_kink_400chains_dispersion.png")

    # wavefunction profile comparison with the 200-chain result
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2),
                             constrained_layout=True)
    ax = axes[0]
    # recompute 200-chain profile from the saved file
    d200 = np.load(HERE / "interlayer_kink_wavefunctions_data.npz")
    yc200 = d200["yc"]
    ax.plot(yc, wf_prof[("K", "lo", "total")], color="tab:blue", lw=1.6,
            label=f"K↓ 400 chains (E={out_wf['K']['E_lo']*1e3:+.2f} meV)")
    ax.plot(yc200, d200["prof_K_lo_total"], color="tab:blue", lw=1.2,
            ls="--", label="K↓ 200 chains")
    ax.plot(yc, wf_prof[("Kp", "lo", "total")], color="tab:red", lw=1.6,
            label=f"K′↑ 400 chains (E={out_wf['Kp']['E_lo']*1e3:+.2f} meV)")
    ax.plot(yc200, d200["prof_Kp_lo_total"], color="tab:red", lw=1.2,
            ls="--", label="K′↑ 200 chains")
    for yw in (y0 - W / 2, y0 + W / 2):
        ax.axvline(yw, color="0.5", lw=0.8, ls=":")
    ax.set_xlim(-45, 45)
    ax.set_xlabel("y (nm)")
    ax.set_ylabel(r"$|\psi(y)|^2$ (nm$^{-1}$)")
    ax.set_title("(a) near-gap doublet density, 400 vs 200 chains")
    ax.legend(fontsize=7, frameon=False)

    ax = axes[1]
    ax.plot(yc, wf_prof[("K", "lo", "top")], color="tab:orange", lw=1.6,
            label="top layer")
    ax.plot(yc, wf_prof[("K", "lo", "bot")], color="tab:blue", lw=1.6,
            label="bottom layer")
    for yw in (y0 - W / 2, y0 + W / 2):
        ax.axvline(yw, color="0.5", lw=0.8, ls=":")
    ax.set_xlim(-45, 45)
    ax.set_xlabel("y (nm)")
    ax.set_ylabel(r"layer-resolved $|\psi(y)|^2$ (nm$^{-1}$)")
    ax.set_title("(b) layer-resolved K↓ density, 400 chains")
    ax.legend(fontsize=8, frameon=False)
    fig.savefig(HERE / "interlayer_kink_400chains_wavefunctions.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved interlayer_kink_400chains_wavefunctions.png")
    print(f"done in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
