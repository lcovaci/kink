"""
Final stage: geometry optimization of the top-exchange / bottom-SOC
valley-selective spin filter at lambda_SV_bottom = 10 meV, and the
dispersion of the best configuration.

Outputs:
  layer_soc_exchange_final.json / .csv
  layer_soc_exchange_final_dispersion.png / _data.npz
  layer_soc_exchange_final_compare.png
"""

import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blg_ribbon_model as blg
import optim_common as oc
import layered_model as lm
from layer_soc_exchange_optimize import evaluate, geometry_y0, layer_params

HERE = pathlib.Path(__file__).resolve().parent
DEVICE = "cuda:1"
N_CHAINS = 200
LSV = 10.0

CANDIDATES = [
    ("ref d0.2 W4 w1", dict(delta0=0.2, W=4.0, wall=1.0, U=None)),
    ("d0.4 W4 w0.5", dict(delta0=0.4, W=4.0, wall=0.5, U=None)),
    ("d0.4 W4 w0.5 U0.1", dict(delta0=0.4, W=4.0, wall=0.5, U=0.10)),
    ("d0.4 W6 w0.5", dict(delta0=0.4, W=6.0, wall=0.5, U=None)),
    ("d0.4 W8 w0.5", dict(delta0=0.4, W=8.0, wall=0.5, U=None)),
    ("d0.4 W8 w0.5 U0.1", dict(delta0=0.4, W=8.0, wall=0.5, U=0.10)),
]


def main():
    t0 = time.time()
    rows = []
    for name, g in CANDIDATES:
        r0 = evaluate(LSV, 0.0, **g)
        if r0 is None:
            print(name, "no doublet at dz=0")
            continue
        dz_star = r0["ds_K"] / (2.0 * r0["wtop"]) * 1e3
        rt = evaluate(LSV, dz_star, **g)
        if rt is None:
            print(name, "no doublet at tuned dz")
            continue
        row = dict(name=name, lsv_mev=LSV, dz_star_mev=dz_star, **g,
                   ds0=r0["ds_K"], wtop=r0["wtop"],
                   **{f"tuned_{k}": v for k, v in rt.items()})
        # composite: valley asymmetry weighted by wall weight & purity
        row["F"] = (rt["valley_asym"] * rt["purity_K"]
                    * (0.5 + 0.5 * np.clip(rt["Pkink"] / 0.9, 0, 1))
                    * (0.5 + 0.5 * np.clip(1 - rt["Pedge"] / 0.3, 0, 1)))
        rows.append(row)
        print(f"{name:22s} ds0={r0['ds_K']*1e3:5.2f} wtop={r0['wtop']:.2f} "
              f"dz*={dz_star:5.2f} tuned ds={rt['ds_K']*1e3:6.2f}/"
              f"{rt['ds_Kp']*1e3:5.2f} ratio={rt['ds_ratio']:.3f} "
              f"asym={rt['valley_asym']*1e3:6.2f} Pk={rt['Pkink']:.2f} "
              f"Pe={rt['Pedge']:.3f} cent={rt['centroid_split']*1e3:.2f} "
              f"F={row['F']*1e3:.2f}")
    oc.save_rows(rows, HERE / "layer_soc_exchange_final.json")
    print(f"candidates done {time.time()-t0:.0f} s")

    best = max(rows, key=lambda r: r["F"])
    print("chosen:", best["name"], "dz*=", best["dz_star_mev"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # comparison bar chart
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2),
                             constrained_layout=True)
    names = [r["name"] for r in rows]
    x = np.arange(len(rows))
    axes[0].bar(x, [r["tuned_ds_K"] * 1e3 for r in rows],
                color="tab:blue", label="ds(K)")
    axes[0].bar(x, [r["tuned_ds_Kp"] * 1e3 for r in rows], color="tab:red",
                label="ds(K')", bottom=[r["tuned_ds_K"] * 1e3 for r in rows],
                alpha=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=30, ha="right", fontsize=7.5)
    axes[0].set_ylabel(r"$\Delta_s$ (meV)")
    axes[0].set_title(r"(a) tuned valley splitting, $\lambda_{SV}$=10 meV")
    axes[0].legend(fontsize=8)
    axes[1].bar(x, [r["tuned_Pkink"] for r in rows], color="tab:green",
                label=r"$P_{\rm wall}$")
    axes[1].bar(x, [r["tuned_Pedge"] for r in rows], color="tab:gray",
                label=r"$P_{\rm edge}$")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=30, ha="right", fontsize=7.5)
    axes[1].set_ylabel("weight")
    axes[1].set_title("(b) localization")
    axes[1].legend(fontsize=8)
    fig.savefig(HERE / "layer_soc_exchange_final_compare.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)

    dispersion(best, best["dz_star_mev"])
    print(f"all done {time.time()-t0:.0f} s")


def dispersion(best, dz_star):
    d0, W, wall = best["delta0"], best["W"], best["wall"]
    U = best.get("U")
    y0 = geometry_y0(N_CHAINS)
    lat = lm.build_lattice_layered(layer_params(LSV, U=U))
    mods = [lm.exchange_modifier(dz_star * 1e-3, "top")]
    mass = blg.kink_antikink(d0, W, wall_width=wall, y0=y0)
    model, lat = oc.build(
        N_CHAINS, mass_profile=mass, edge_potential=0.4, edge_width=1.0,
        modifiers=mods, lattice=lat,
    )
    qs = np.linspace(-0.4, 0.4, 81)
    data = {}
    for tag, kc in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        recs = oc.analyze(
            model, lat, kc + qs, device=DEVICE, batch=8, e_max=0.20,
            kink_half=3.0, edge_half=2.0, y0=y0,
            kink_centers=[y0 - W / 2.0, y0 + W / 2.0],
        )
        for key in ("E", "S", "Pkink", "Pedge"):
            data[f"{tag}_{key}"] = np.concatenate([r[key] for r in recs])
        data[f"{tag}_q"] = np.concatenate(
            [np.full(len(r["E"]), r["k"] - kc) for r in recs])
    np.savez(HERE / "layer_soc_exchange_final_dispersion_data.npz",
             q=qs, **data)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.8), sharey=True,
                             constrained_layout=True)
    for ax, tag, title in ((axes[0], "K", "K valley"),
                           (axes[1], "Kp", r"K$'$ valley")):
        loc = np.clip((data[f"{tag}_Pkink"] - 0.10) / 0.35, 0, 1)
        sc = ax.scatter(data[f"{tag}_q"], data[f"{tag}_E"],
                        c=data[f"{tag}_S"], s=3 + 27 * loc,
                        cmap="RdBu_r", vmin=-1, vmax=1, linewidths=0.15,
                        edgecolors="0.35", rasterized=True)
        ax.axhline(0, color="0.6", lw=0.6)
        ax.axvline(0, color="0.75", lw=0.6, ls=":")
        ax.set_xlim(-0.4, 0.4)
        ax.set_ylim(-0.20, 0.20)
        ax.set_xlabel(r"$q$ (nm$^{-1}$)")
        ax.set_title(title)
    axes[0].set_ylabel("E (eV)")
    fig.colorbar(sc, ax=axes, fraction=0.03, pad=0.02,
                 label=r"$\langle s_z \rangle$")
    fig.suptitle(
        rf"{best['name']}: top exchange $\Delta_Z$={dz_star:.2f} meV, "
        rf"bottom $\lambda_{{SV}}$={LSV:.0f} meV, 200 chains",
        fontsize=9.5,
    )
    fig.savefig(HERE / "layer_soc_exchange_final_dispersion.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print("saved layer_soc_exchange_final_dispersion.png")


if __name__ == "__main__":
    main()
