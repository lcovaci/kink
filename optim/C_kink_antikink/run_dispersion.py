"""
Full dispersion of the best kink-antikink geometries.

For each configuration: q in [-0.5, 0.5] nm^-1, 101 points around both K and
K', 150 chains, edge_potential 0.4 eV, |E| <= 0.15 eV.

Encoding in the figure:
  colour          = <s_z>
  marker size     = Pwall_L + Pwall_R           (total wall weight)
  marker edge     = navy if the state sits mostly on the left wall,
                    dark red if mostly on the right wall.

Outputs: dispersion_<tag>.png / dispersion_<tag>_data.npz
"""

import sys, pathlib
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

import optim_common as oc  # noqa: E402
import blg_ribbon_model as blg  # noqa: E402

WALL_HALF = 3.0
E_MAX = 0.15
Q_MAX = 0.5
N_Q = 101

CONFIGS = [
    dict(tag="best", W=2.0, width=1.0, delta0=0.2, lam_sv=1.0e-3),   # top score
    dict(tag="W8", W=8.0, width=1.0, delta0=0.2, lam_sv=1.0e-3),     # best resolved walls
]


def compute(cfg):
    params = dict(blg.PARAMS)
    params["lam_sv"] = cfg["lam_sv"]
    params["lam_R"] = 0.1e-3
    model0, _ = blg.build_model(n_chains=150, params=params)
    y0 = 0.5 * (model0.system.y.min() + model0.system.y.max())
    W = cfg["W"]
    model, lat = oc.build(
        150, params=params,
        mass_profile=blg.kink_antikink(cfg["delta0"], W, wall_width=cfg["width"], y0=y0),
        edge_potential=0.4, edge_width=1.0,
    )
    names, y, layer, up = blg.site_data(model, lat)
    masks = {"Pwall_L": np.abs(y - (y0 - W / 2)) < WALL_HALF,
             "Pwall_R": np.abs(y - (y0 + W / 2)) < WALL_HALF}
    qs = np.linspace(-Q_MAX, Q_MAX, N_Q)
    out = {}
    for tag, k0 in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        recs = oc.analyze(model, lat, k0 + qs, device="cuda:1", batch=16,
                          e_max=E_MAX, kink_half=W / 2 + WALL_HALF, y0=y0,
                          extra_masks=masks)
        d = {k: [] for k in ("q", "E", "S", "PL", "PR", "Pe")}
        for rec, q in zip(recs, qs):
            n = len(rec["E"])
            d["q"].extend([q] * n)
            d["E"].extend(rec["E"])
            d["S"].extend(rec["S"])
            d["PL"].extend(rec["Pwall_L"])
            d["PR"].extend(rec["Pwall_R"])
            d["Pe"].extend(rec["Pedge"])
        out[tag] = {k: np.array(v) for k, v in d.items()}
        print(f"  {cfg['tag']} {tag}: {len(out[tag]['q'])} states", flush=True)
    return out


def plot(cfg, data):
    plt.rcParams.update({"font.size": 10, "axes.linewidth": 0.8,
                         "savefig.dpi": 300})
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), sharey=True,
                             constrained_layout=True)
    for ax, tag, title in zip(axes, ("K", "Kp"), ("K valley", r"$K'$ valley")):
        d = data[tag]
        tot = d["PL"] + d["PR"]
        loc = np.clip((tot - 0.10) / 0.5, 0, 1)
        sizes = 4.0 + 70.0 * loc
        left = d["PL"] >= d["PR"]
        edge = np.where(left, "#1f3b73", "#8b1a1a")
        sc = ax.scatter(d["q"], d["E"], c=d["S"], s=sizes, cmap="RdBu_r",
                        vmin=-1, vmax=1, edgecolors=edge, linewidths=0.35,
                        rasterized=True, zorder=3)
        ax.axhline(0, color="0.6", lw=0.6)
        ax.axvline(0, color="0.75", lw=0.6, ls=":")
        ax.set_xlim(-Q_MAX, Q_MAX)
        ax.set_ylim(-E_MAX, E_MAX)
        ax.set_xlabel(r"$q$ (nm$^{-1}$)")
        ax.set_title(title)
        if tag == "K":
            ax.set_ylabel("E (eV)")
    cb = fig.colorbar(sc, ax=axes, fraction=0.035, pad=0.02)
    cb.set_label(r"$\langle s_z\rangle$")
    handles = [
        Line2D([], [], marker="o", ls="", markerfacecolor="0.6",
               markeredgecolor="#1f3b73", markersize=6, label="left wall"),
        Line2D([], [], marker="o", ls="", markerfacecolor="0.6",
               markeredgecolor="#8b1a1a", markersize=6, label="right wall"),
        Line2D([], [], marker="o", ls="", markerfacecolor="0.6",
               markeredgecolor="0.35", markersize=np.sqrt(74), label="wall weight 100%"),
        Line2D([], [], marker="o", ls="", markerfacecolor="0.6",
               markeredgecolor="0.35", markersize=np.sqrt(4 + 70 * 0.5), label="wall weight 50%"),
    ]
    axes[0].legend(handles=handles, loc="upper left", frameon=False,
                   fontsize=8, labelspacing=1.0)
    fig.suptitle(
        f"Kink-antikink {cfg['tag']}: W={cfg['W']:.0f} nm, w={cfg['width']:g} nm, "
        rf"$\Delta_0$={cfg['delta0']:.2f} eV, $\lambda_{{SV}}$={cfg['lam_sv']*1e3:.1f} meV, "
        r"$\lambda_R$=0.1 meV, $V_{\rm edge}$=0.4 eV, 150 chains", fontsize=10.5)
    path = HERE / f"dispersion_{cfg['tag']}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def main():
    for cfg in CONFIGS:
        print(f"config {cfg['tag']}: W={cfg['W']}", flush=True)
        data = compute(cfg)
        npz = {}
        for tag in ("K", "Kp"):
            for k, v in data[tag].items():
                npz[f"{tag}_{k}"] = v
        npz.update(W=cfg["W"], wall_width=cfg["width"], delta0=cfg["delta0"],
                   lam_sv=cfg["lam_sv"], q=qs_global)
        np.savez(HERE / f"dispersion_{cfg['tag']}_data.npz", **npz)
        plot(cfg, data)


qs_global = np.linspace(-Q_MAX, Q_MAX, N_Q)

if __name__ == "__main__":
    main()
