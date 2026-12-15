"""
Optimization of the layer-selective filter:
top-layer magnetic exchange + bottom-layer SOC.

Two stages, 200 chains (1600 sites), GPU complex128:

1. Fine Delta_Z tuning for bottom-layer lambda_SV = 2, 5, 10, 20 meV:
   locate the exchange at which the spin splitting of one valley is
   cancelled (ds_small -> 0), leaving the other valley at 2*ds0.
   Reports the tuning rule Delta_Z* = ds0 / (2 w_top) and the quality
   of the valley-selective filter (ds ratio, purity, localization).

2. Geometry scan (kink-antikink W, wall width w, mass Delta0) at
   lambda_SV_bottom = 5 meV: how geometry changes the zero-field
   splitting ds0, the top-layer weight w_top, and the achievable
   valley asymmetry 2*ds0.

Plus a U (layer potential) scan and the dispersion of the best tuned
configuration.

Outputs:
  layer_soc_exchange_fine.json/.csv
  layer_soc_exchange_geometry.json/.csv
  layer_soc_exchange_optimize.png
  layer_soc_exchange_tuned_dispersion.png / _data.npz
"""

import pathlib
import time

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import blg_ribbon_model as blg
import optim_common as oc
import layered_model as lm

HERE = pathlib.Path(__file__).resolve().parent
DEVICE = "cuda:1"
N_CHAINS = 200
E_MAX = 0.20
KINK_HALF = 3.0
LR = 0.0        # meV bottom Rashba: 0 keeps spin an exact label at cancellation
LINT = 0.02     # meV bare intrinsic SOC

LSV_LIST = (2.0, 5.0, 10.0, 20.0)
DZ_FINE = np.arange(0.0, 8.01, 0.25)

GEOM_D0 = (0.1, 0.2, 0.4)
GEOM_W = (2.0, 4.0, 8.0)
GEOM_WALL = (0.5, 1.0)
U_LIST = (0.0, 0.02, 0.05, 0.10)


def geometry_y0(n=N_CHAINS):
    m0, _ = oc.build(n)
    return 0.5 * (m0.system.y.min() + m0.system.y.max())


def layer_params(lsv_mev, lr_mev=LR, lint_mev=LINT, U=None):
    p = dict(
        lam_int_top=0.0, lam_sv_top=0.0, lam_R_top=0.0,
        lam_int_bottom=lint_mev * 1e-3,
        lam_sv_bottom=lsv_mev * 1e-3,
        lam_R_bottom=lr_mev * 1e-3,
    )
    if U is not None:
        p["U"] = U
    return p


def evaluate(lsv_mev, dz_mev, delta0=0.2, wall=1.0, W=4.0, U=None,
             lr_mev=LR, n=N_CHAINS):
    """Strict wall-doublet metrics at K and K'."""
    y0 = geometry_y0(n)
    lat = lm.build_lattice_layered(layer_params(lsv_mev, lr_mev, U=U))
    mods = [lm.exchange_modifier(dz_mev * 1e-3, "top")] if dz_mev else []
    mass = blg.kink_antikink(delta0, W, wall_width=wall, y0=y0)
    model, lat = oc.build(
        n, mass_profile=mass, edge_potential=0.4, edge_width=1.0,
        modifiers=mods, lattice=lat,
    )
    names, y, layer, up = blg.site_data(model, lat)
    top = np.array(layer, dtype=bool)
    extra = {"Ptop": top}
    out = {}
    for tag, k in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        rec = oc.analyze(
            model, lat, [k], device=DEVICE, batch=2, e_max=E_MAX,
            kink_half=KINK_HALF, edge_half=2.0, y0=y0, extra_masks=extra,
            kink_centers=[y0 - W / 2.0, y0 + W / 2.0],
        )[0]
        pair = lm.select_wall_doublet(rec, p_min=0.5, max_split=0.035,
                                      e_max=E_MAX)
        if pair is None:
            return None
        out[f"ds_{tag}"] = pair["ds"]
        out[f"centroid_{tag}"] = pair["centroid"]
        out[f"purity_{tag}"] = pair["purity"]
        out[f"Pkink_{tag}"] = pair["Pkink"]
        out[f"Pedge_{tag}"] = pair["Pedge"]
        out[f"wtop_{tag}"] = pair.get("Ptop", np.nan)
    out["valley_asym"] = abs(out["ds_K"] - out["ds_Kp"])
    out["ds_small"] = min(out["ds_K"], out["ds_Kp"])
    out["ds_large"] = max(out["ds_K"], out["ds_Kp"])
    out["ds_ratio"] = out["ds_small"] / out["ds_large"]
    out["centroid_split"] = abs(out["centroid_K"] - out["centroid_Kp"])
    out["wtop"] = 0.5 * (out["wtop_K"] + out["wtop_Kp"])
    out["Pkink"] = 0.5 * (out["Pkink_K"] + out["Pkink_Kp"])
    out["Pedge"] = 0.5 * (out["Pedge_K"] + out["Pedge_Kp"])
    return out


def main():
    t0 = time.time()
    # ---------------------------------------------------- fine dz tuning
    fine_rows = []
    for lsv in LSV_LIST:
        for dz in DZ_FINE:
            res = evaluate(lsv, dz)
            if res is None:
                continue
            row = dict(lsv_mev=lsv, dz_mev=float(dz), **res)
            fine_rows.append(row)
            if abs(dz - round(dz)) < 1e-9 and int(round(dz)) % 2 == 0:
                print(f"lsv={lsv:4.1f} dz={dz:4.1f}  ds={row['ds_K']*1e3:5.2f}/"
                      f"{row['ds_Kp']*1e3:5.2f} asym={row['valley_asym']*1e3:5.2f} "
                      f"pur={row['purity_K']:.2f} Pk={row['Pkink_K']:.2f}")
        print(f"--- lsv={lsv} done {time.time()-t0:.0f} s ---")
    oc.save_rows(fine_rows, HERE / "layer_soc_exchange_fine.json")

    # optimal tuning point per lsv: smallest ds_small with purity>0.95
    opt_tuned = {}
    for lsv in LSV_LIST:
        cand = [r for r in fine_rows if r["lsv_mev"] == lsv
                and r["purity_K"] > 0.95 and r["purity_Kp"] > 0.95
                and r["Pkink"] > 0.4]
        best = min(cand, key=lambda r: r["ds_small"])
        opt_tuned[lsv] = best
        ds0 = [r for r in fine_rows
               if r["lsv_mev"] == lsv and r["dz_mev"] == 0.0][0]
        print(f"TUNED lsv={lsv:4.1f}: dz*={best['dz_mev']:.1f} meV  "
              f"ds={best['ds_K']*1e3:.2f}/{best['ds_Kp']*1e3:.2f}  "
              f"ratio={best['ds_ratio']:.3f}  asym={best['valley_asym']*1e3:.2f}  "
              f"cent={best['centroid_split']*1e3:.2f}  "
              f"(ds0={ds0['ds_K']*1e3:.2f}, w_top={ds0['wtop']:.2f}, "
              f"rule dz={ds0['ds_K']/(2*ds0['wtop'])*1e3:.2f})")

    # ---------------------------------------------------- geometry scan
    geo_rows = []
    for d0 in GEOM_D0:
        for W in GEOM_W:
            for wall in GEOM_WALL:
                r0 = evaluate(5.0, 0.0, delta0=d0, wall=wall, W=W)
                if r0 is None:
                    continue
                ds0 = r0["ds_K"]
                wt = r0["wtop"]
                dz_star = ds0 / (2.0 * wt) * 1e3       # meV
                rt = evaluate(5.0, dz_star, delta0=d0, wall=wall, W=W)
                row = dict(delta0=d0, W=W, wall=wall, ds0=ds0, wtop=wt,
                           dz_star_mev=dz_star)
                if rt is None:
                    continue
                row.update({f"run_{k}": v for k, v in rt.items()})
                geo_rows.append(row)
                print(f"geo d0={d0} W={W} w={wall}: ds0={ds0*1e3:.2f} "
                      f"wtop={wt:.2f} dz*={dz_star:.2f} "
                      f"tuned ds={rt['ds_K']*1e3:.2f}/{rt['ds_Kp']*1e3:.2f} "
                      f"asym={rt['valley_asym']*1e3:.2f} Pk={rt['Pkink']:.2f}")
    oc.save_rows(geo_rows, HERE / "layer_soc_exchange_geometry.json")
    print(f"geometry done {time.time()-t0:.0f} s")

    # ---------------------------------------------------- U scan
    u_rows = []
    for U in U_LIST:
        r0 = evaluate(5.0, 0.0, U=U)
        if r0 is None:
            continue
        dz_star = r0["ds_K"] / (2.0 * r0["wtop"]) * 1e3
        rt = evaluate(5.0, dz_star, U=U)
        if rt is None:
            continue
        u_rows.append(dict(U=U, dz_star_mev=dz_star,
                           **{f"zero_{k}": v for k, v in r0.items()},
                           **{f"tuned_{k}": v for k, v in rt.items()}))
        print(f"U={U}: ds0={r0['ds_K']*1e3:.2f} wtop={r0['wtop']:.2f} "
              f"dz*={dz_star:.2f} tuned ds={rt['ds_K']*1e3:.2f}/"
              f"{rt['ds_Kp']*1e3:.2f} Pk={rt['Pkink']:.2f}")
    oc.save_rows(u_rows, HERE / "layer_soc_exchange_U.json")

    # ---------------------------------------------------- figures
    plot_optimize(fine_rows, geo_rows, opt_tuned)

    # ------------------------------------------ dispersion of best tuned
    lsv_pick = 10.0
    best = opt_tuned[lsv_pick]
    dispersion(lsv_pick, best["dz_mev"])

    print(f"all done in {time.time()-t0:.0f} s")


def plot_optimize(fine_rows, geo_rows, opt_tuned):
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.0),
                             constrained_layout=True)

    ax = axes[0, 0]
    for lsv, col in zip(LSV_LIST, ("tab:blue", "tab:orange",
                                    "tab:green", "tab:red")):
        sel = sorted([r for r in fine_rows if r["lsv_mev"] == lsv],
                     key=lambda r: r["dz_mev"])
        dz = [r["dz_mev"] for r in sel]
        ax.plot(dz, [r["ds_K"] * 1e3 for r in sel], "-", color=col,
                label=rf"K, $\lambda_{{SV}}$={lsv:.0f}")
        ax.plot(dz, [r["ds_Kp"] * 1e3 for r in sel], "--", color=col,
                alpha=0.7)
    ax.set_xlabel(r"top-layer $\Delta_Z$ (meV)")
    ax.set_ylabel(r"$\Delta_s$ (meV)")
    ax.set_title(r"(a) ds(K) solid, ds(K') dashed (bottom $\lambda_R$=0)")
    ax.legend(fontsize=7)
    ax.set_xlim(0, 8)

    ax = axes[0, 1]
    for lsv, col in zip(LSV_LIST, ("tab:blue", "tab:orange",
                                    "tab:green", "tab:red")):
        sel = sorted([r for r in fine_rows if r["lsv_mev"] == lsv],
                     key=lambda r: r["dz_mev"])
        dz = [r["dz_mev"] for r in sel]
        ax.plot(dz, [r["ds_ratio"] for r in sel], "-", color=col, label=lsv)
        b = opt_tuned[lsv]
        ax.plot(b["dz_mev"], b["ds_ratio"], "k*", ms=10)
    ax.set_xlabel(r"top-layer $\Delta_Z$ (meV)")
    ax.set_ylabel(r"$\Delta_s^{\rm small}/\Delta_s^{\rm large}$")
    ax.set_title("(b) valley selectivity ratio (star = optimum)")
    ax.legend(fontsize=7, title=r"$\lambda_{SV}$ bottom")
    ax.set_xlim(0, 8)

    ax = axes[1, 0]
    for lsv, col in zip(LSV_LIST, ("tab:blue", "tab:orange",
                                    "tab:green", "tab:red")):
        sel = sorted([r for r in fine_rows if r["lsv_mev"] == lsv],
                     key=lambda r: r["dz_mev"])
        dz = [r["dz_mev"] for r in sel]
        ax.plot(dz, [r["valley_asym"] * 1e3 for r in sel], "-", color=col,
                label=rf"$\lambda_{{SV}}$={lsv:.0f}")
    ax.set_xlabel(r"top-layer $\Delta_Z$ (meV)")
    ax.set_ylabel(r"$|ds(K)-ds(K')|$ (meV)")
    ax.set_title("(c) valley asymmetry saturates at $2\,ds_0$")
    ax.legend(fontsize=7)
    ax.set_xlim(0, 8)

    ax = axes[1, 1]
    sel = sorted([r for r in fine_rows if r["lsv_mev"] == 10.0],
                 key=lambda r: r["dz_mev"])
    dz = [r["dz_mev"] for r in sel]
    ax.plot(dz, [r["centroid_split"] * 1e3 for r in sel], "o-",
            label="centroid split")
    ax.plot(dz, [r["purity_K"] for r in sel], "s--", label="purity K")
    ax.plot(dz, [r["Pkink_K"] for r in sel], "^:", label=r"$P_{\rm wall}$ K")
    ax.set_xlabel(r"top-layer $\Delta_Z$ (meV)")
    ax.set_title(r"(d) rigid splitting, purity, localization ($\lambda_{SV}$=10)")
    ax.legend(fontsize=8)
    ax.set_xlim(0, 8)

    # add geometry inset panel via separate figure
    fig.savefig(HERE / "layer_soc_exchange_optimize.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print("saved layer_soc_exchange_optimize.png")

    # geometry figure
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4),
                             constrained_layout=True)
    ax = axes[0]
    for W, mk in ((2.0, "o-"), (4.0, "s--"), (8.0, "^:")):
        for wall, col in ((0.5, "tab:blue"), (1.0, "tab:red")):
            sel = sorted([r for r in geo_rows if r["W"] == W
                          and r["wall"] == wall],
                         key=lambda r: r["delta0"])
            ax.plot([r["delta0"] for r in sel],
                    [r["ds0"] * 1e3 for r in sel], mk, color=col,
                    label=f"W={W:.0f}, w={wall}")
    ax.set_xlabel(r"$\Delta_0$ (eV)")
    ax.set_ylabel(r"zero-field $\Delta_s$ (meV)")
    ax.set_title(r"(a) bottom-SOC $\Delta_s$ ($\lambda_{SV}$=5 meV)")
    ax.legend(fontsize=7)
    ax = axes[1]
    for W, mk in ((2.0, "o-"), (4.0, "s--"), (8.0, "^:")):
        for wall, col in ((0.5, "tab:blue"), (1.0, "tab:red")):
            sel = sorted([r for r in geo_rows if r["W"] == W
                          and r["wall"] == wall],
                         key=lambda r: r["delta0"])
            ax.plot([r["delta0"] for r in sel],
                    [r["run_valley_asym"] * 1e3 for r in sel], mk,
                    color=col, label=f"W={W:.0f}, w={wall}")
    ax.set_xlabel(r"$\Delta_0$ (eV)")
    ax.set_ylabel("tuned valley asymmetry (meV)")
    ax.set_title("(b) tuned asymmetry")
    ax.legend(fontsize=7)
    fig.savefig(HERE / "layer_soc_exchange_geometry.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print("saved layer_soc_exchange_geometry.png")


def dispersion(lsv_mev, dz_mev):
    y0 = geometry_y0(N_CHAINS)
    lat = lm.build_lattice_layered(layer_params(lsv_mev))
    mods = [lm.exchange_modifier(dz_mev * 1e-3, "top")] if dz_mev else []
    mass = blg.kink_antikink(0.2, 4.0, wall_width=1.0, y0=y0)
    model, lat = oc.build(
        N_CHAINS, mass_profile=mass, edge_potential=0.4, edge_width=1.0,
        modifiers=mods, lattice=lat,
    )
    qs = np.linspace(-0.4, 0.4, 81)
    data = {}
    for tag, kc in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        recs = oc.analyze(
            model, lat, kc + qs, device=DEVICE, batch=8, e_max=E_MAX,
            kink_half=KINK_HALF, edge_half=2.0, y0=y0,
            kink_centers=[y0 - 2.0, y0 + 2.0],
        )
        for key in ("E", "S", "Pkink", "Pedge"):
            data[f"{tag}_{key}"] = np.concatenate([r[key] for r in recs])
        data[f"{tag}_q"] = np.concatenate(
            [np.full(len(r["E"]), r["k"] - kc) for r in recs])
    np.savez(HERE / "layer_soc_exchange_tuned_dispersion_data.npz",
             q=qs, **data)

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
        ax.set_ylim(-E_MAX, E_MAX)
        ax.set_xlabel(r"$q$ (nm$^{-1}$)")
        ax.set_title(title)
    axes[0].set_ylabel("E (eV)")
    fig.colorbar(sc, ax=axes, fraction=0.03, pad=0.02,
                 label=r"$\langle s_z \rangle$")
    fig.suptitle(
        rf"Tuned layer-selective filter: top $\Delta_Z$={dz_mev:.1f} meV, "
        rf"bottom $\lambda_{{SV}}$={lsv_mev:.0f} meV, 200 chains",
        fontsize=9.5,
    )
    fig.savefig(HERE / "layer_soc_exchange_tuned_dispersion.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print("saved layer_soc_exchange_tuned_dispersion.png")


if __name__ == "__main__":
    main()
