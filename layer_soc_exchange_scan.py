"""
Layer-selective spin-orbit / magnetic exchange optimization.

Top (proximitized) layer: out-of-plane magnetic exchange  Delta_Z s_z
Bottom layer:            spin-orbit coupling  (Rashba lambda_R,
                         sublattice-resolved intrinsic lambda_SV,
                         intrinsic lambda_int)
Top layer has NO SOC; bottom layer has NO exchange.

Base geometry (synthesis winner):
  kink-antikink W=4 nm, w=1 nm, Delta0=0.2 eV,
  V_edge=0.4 eV, 200 chains (1600 sites).

Metrics at each valley (K, K'):
  ds_K, ds_Kp      spin splitting of the lowest wall pair
  purity_K, Kp     min |<s_z>| of the pair (0 if same spin)
  Pkink, Pedge     wall / edge weight of the pair
  centroid         (E_low + E_high)/2 of the pair
  valley_asym      |ds_K - ds_Kp|
  centroid_split   |centroid_K - centroid_Kp|
  V_metric         rank-matched mean |E_i(K) - E_i(K')|, 4 lowest wall levels

Composite score (spin-valley asymmetry of the filter):
  score = valley_asym * (0.5+0.5*purity) * (0.5+0.5*loc) * (0.5+0.5*iso)
  loc = clip((Pkink-0.15)/0.35, 0, 1)
  iso = clip(1-Pedge/0.3, 0, 1)

Outputs:
  layer_soc_exchange_results.json / .csv
  layer_soc_exchange_scan.png
  layer_soc_exchange_best.png / .npz   (dispersion of the optimum)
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
W_DOMAIN = 4.0
W_WALL = 1.0
DELTA0 = 0.2
EDGE_POT = 0.40
KINK_HALF = 3.0
E_MAX = 0.20
N_LEVELS = 4

DZ_MEV = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0)
LR_MEV = (0.0, 0.3, 1.0, 3.0, 10.0)
LSV_MEV = (0.0, 2.0, 5.0, 10.0, 20.0)
LINT_MEV = 0.02


def geometry():
    m0, _ = oc.build(N_CHAINS)
    ymin, ymax = m0.system.y.min(), m0.system.y.max()
    return ymin, ymax, 0.5 * (ymin + ymax)


YMIN, YMAX, Y0 = geometry()


def layer_params(lr_mev, lsv_mev, lint_mev=LINT_MEV):
    return dict(
        lam_int_top=0.0, lam_sv_top=0.0, lam_R_top=0.0,
        lam_int_bottom=lint_mev * 1e-3,
        lam_sv_bottom=lsv_mev * 1e-3,
        lam_R_bottom=lr_mev * 1e-3,
    )


def make_model(dz_mev, lr_mev, lsv_mev, lint_mev=LINT_MEV):
    lat = lm.build_lattice_layered(layer_params(lr_mev, lsv_mev, lint_mev))
    mods = [lm.exchange_modifier(dz_mev * 1e-3, "top")] if dz_mev else []
    mass = blg.kink_antikink(DELTA0, W_DOMAIN, wall_width=W_WALL, y0=Y0)
    model, lat = oc.build(
        N_CHAINS, mass_profile=mass, edge_potential=EDGE_POT,
        edge_width=1.0, modifiers=mods, lattice=lat,
    )
    return model, lat


def valley_levels(model, lat, k):
    rec = oc.analyze(
        model, lat, [k], device=DEVICE, batch=2, e_max=E_MAX,
        kink_half=KINK_HALF, edge_half=2.0, y0=Y0,
        kink_centers=[Y0 - W_DOMAIN / 2.0, Y0 + W_DOMAIN / 2.0],
    )[0]
    pair = lm.select_wall_doublet(rec, p_min=0.5, max_split=0.035,
                                  e_max=E_MAX)
    idx = np.where(rec["Pkink"] >= 0.5)[0]
    idx = idx[np.argsort(rec["E"][idx])][:N_LEVELS]
    return dict(
        pair=pair,
        E=rec["E"][idx], S=rec["S"][idx],
        Pk=rec["Pkink"][idx], Pe=rec["Pedge"][idx],
        allE=rec["E"][idx], allS=rec["S"][idx],
    )


def evaluate(dz_mev, lr_mev, lsv_mev, lint_mev=LINT_MEV):
    model, lat = make_model(dz_mev, lr_mev, lsv_mev, lint_mev)
    out = {}
    for tag, k in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        lv = valley_levels(model, lat, k)
        p = lv["pair"]
        if p is None:
            return None
        out[f"ds_{tag}"] = p["ds"]
        out[f"centroid_{tag}"] = p["centroid"]
        out[f"purity_{tag}"] = p["purity"]
        out[f"Pkink_{tag}"] = p["Pkink"]
        out[f"Pedge_{tag}"] = p["Pedge"]
        for i in range(len(lv["E"])):
            out[f"E{i}_{tag}"] = float(lv["E"][i])
            out[f"S{i}_{tag}"] = float(lv["S"][i])
    n = N_LEVELS
    diffs = [abs(out[f"E{i}_K"] - out[f"E{i}_Kp"]) for i in range(n)
             if np.isfinite(out[f"E{i}_K"]) and np.isfinite(out[f"E{i}_Kp"])]
    out["V_metric"] = float(np.mean(diffs)) if diffs else np.nan
    out["valley_asym"] = abs(out["ds_K"] - out["ds_Kp"])
    out["spin_transfer"] = out["ds_K"] - out["ds_Kp"]
    out["centroid_split"] = abs(out["centroid_K"] - out["centroid_Kp"])
    purity = 0.5 * (out["purity_K"] + out["purity_Kp"])
    pk = 0.5 * (out["Pkink_K"] + out["Pkink_Kp"])
    pe = 0.5 * (out["Pedge_K"] + out["Pedge_Kp"])
    loc = np.clip((pk - 0.15) / 0.35, 0, 1)
    iso = np.clip(1.0 - pe / 0.3, 0, 1)
    out["score"] = float(
        out["valley_asym"] * (0.5 + 0.5 * purity)
        * (0.5 + 0.5 * loc) * (0.5 + 0.5 * iso)
    )
    return out


def main():
    t0 = time.time()
    rows = []
    for dz in DZ_MEV:
        for lr in LR_MEV:
            for lsv in LSV_MEV:
                res = evaluate(dz, lr, lsv)
                if res is None:
                    continue
                row = dict(dz_mev=dz, lam_R_bot_mev=lr, lam_sv_bot_mev=lsv,
                           lam_int_bot_mev=LINT_MEV, **res)
                rows.append(row)
                print(
                    f"dz={dz:4.1f} LR={lr:4.1f} LSV={lsv:4.1f}  "
                    f"ds={row['ds_K']*1e3:5.2f}/{row['ds_Kp']*1e3:5.2f}  "
                    f"asym={row['valley_asym']*1e3:5.2f}  "
                    f"cent={row['centroid_split']*1e3:5.2f}  "
                    f"pur={row['purity_K']:.2f}  Pk={row['Pkink_K']:.2f}  "
                    f"Pe={row['Pedge_K']:.3f}  score={row['score']*1e3:6.2f}"
                )
        print(f"--- dz={dz} done, {time.time()-t0:.1f} s ---")

    oc.save_rows(rows, HERE / "layer_soc_exchange_results.json")
    print(f"scan done: {len(rows)} configs in {time.time()-t0:.1f} s")

    # ------------------------------------------------------------- figures
    valid = [r for r in rows if r["purity_K"] > 0.9 and r["purity_Kp"] > 0.9
             and r["Pkink_K"] > 0.4]
    best = max(valid, key=lambda r: r["score"])
    print("BEST:", {k: best[k] for k in
                    ("dz_mev", "lam_R_bot_mev", "lam_sv_bot_mev",
                     "ds_K", "ds_Kp", "valley_asym", "centroid_split",
                     "V_metric", "purity_K", "Pkink_K", "Pedge_K",
                     "score")})

    by = {(r["dz_mev"], r["lam_R_bot_mev"], r["lam_sv_bot_mev"]): r
          for r in rows}
    lr_arr = np.array(LR_MEV)
    lsv_arr = np.array(LSV_MEV)

    fig, axes = plt.subplots(2, 3, figsize=(13.0, 8.0),
                             constrained_layout=True)
    # (a) valley_asym vs lam_sv for selected dz, LR=3
    ax = axes[0, 0]
    for dz in (1, 2, 4, 8, 16):
        ys = [by[(dz, 3.0, lsv)]["valley_asym"] * 1e3 for lsv in lsv_arr]
        ax.plot(lsv_arr, ys, "o-", label=rf"$\Delta_Z$={dz}")
    ax.set_xlabel(r"$\lambda_{SV}$ bottom (meV)")
    ax.set_ylabel("valley asymmetry |ds(K)-ds(K')| (meV)")
    ax.set_title(r"(a) $\lambda_R$=3 meV")
    ax.legend(fontsize=7)

    # (b) valley_asym vs lam_R for dz=8
    ax = axes[0, 1]
    for lsv in (2, 5, 10, 20):
        ys = [by[(8, lr, lsv)]["valley_asym"] * 1e3 for lr in lr_arr]
        ax.plot(lr_arr, ys, "o-", label=rf"$\lambda_{{SV}}$={lsv}")
    ax.set_xlabel(r"$\lambda_R$ bottom (meV)")
    ax.set_title(r"(b) $\Delta_Z$=8 meV")
    ax.legend(fontsize=7)

    # (c) ds_K vs ds_Kp at dz=8
    ax = axes[0, 2]
    for lsv in (2, 5, 10, 20):
        x = [by[(8, lr, lsv)]["ds_K"] * 1e3 for lr in lr_arr]
        y = [by[(8, lr, lsv)]["ds_Kp"] * 1e3 for lr in lr_arr]
        ax.plot(x, y, "o-", label=rf"$\lambda_{{SV}}$={lsv}")
    lim = max(max(r["ds_K"], r["ds_Kp"]) for r in rows) * 1e3
    ax.plot([0, lim], [0, lim], "k:", lw=0.8)
    ax.set_xlabel("ds(K) (meV)")
    ax.set_ylabel("ds(K') (meV)")
    ax.set_title(r"(c) valley-asymmetric splitting, $\Delta_Z$=8")
    ax.legend(fontsize=7)

    # (d) centroid split vs dz for selected bottom SOC
    ax = axes[1, 0]
    for lr, lsv, mk in ((0.3, 2, "o-"), (3, 10, "s-"), (10, 20, "^-"),
                        (0, 0, "k:")):
        ys = [by[(dz, lr, lsv)]["centroid_split"] * 1e3 for dz in DZ_MEV]
        ax.plot(DZ_MEV, ys, mk, label=rf"$\lambda_R$={lr},$\lambda_{{SV}}$={lsv}")
    ax.set_xlabel(r"$\Delta_Z$ top (meV)")
    ax.set_ylabel(r"$|$centroid$_{K}$-centroid$_{K'}|$ (meV)")
    ax.set_title("(d) rigid valley splitting")
    ax.legend(fontsize=7)

    # (e) score map dan
    ax = axes[1, 1]
    for dz in (2, 4, 8, 16):
        ys = [by[(dz, 3.0, lsv)]["score"] * 1e3 for lsv in lsv_arr]
        ax.plot(lsv_arr, ys, "o-", label=rf"$\Delta_Z$={dz}")
    ax.set_xlabel(r"$\lambda_{SV}$ bottom (meV)")
    ax.set_ylabel("score (meV)")
    ax.set_title(r"(e) filter score, $\lambda_R$=3 meV")
    ax.legend(fontsize=7)

    # (f) localization vs exchange
    ax = axes[1, 2]
    for lr, lsv, mk in ((0.3, 2, "o-"), (3, 10, "s-"), (10, 20, "^-")):
        ys = [by[(dz, lr, lsv)]["Pkink_K"] for dz in DZ_MEV]
        ax.plot(DZ_MEV, ys, mk, label=rf"$\lambda_R$={lr},$\lambda_{{SV}}$={lsv}")
    ax.set_xlabel(r"$\Delta_Z$ top (meV)")
    ax.set_ylabel(r"$P_{\rm wall}$ at K")
    ax.set_title("(f) localization vs top exchange")
    ax.legend(fontsize=7)

    fig.suptitle("Top-layer exchange + bottom-layer SOC on the 200-chain "
                 "kink-antikink filter", fontsize=11)
    fig.savefig(HERE / "layer_soc_exchange_scan.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print("saved layer_soc_exchange_scan.png")

    # --------------------------------------------- dispersion of the winner
    dispersion(best)


def dispersion(best):
    dz = best["dz_mev"]
    lr = best["lam_R_bot_mev"]
    lsv = best["lam_sv_bot_mev"]
    model, lat = make_model(dz, lr, lsv)
    qs = np.linspace(-0.4, 0.4, 81)
    data = {}
    for tag, kc in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        recs = oc.analyze(
            model, lat, kc + qs, device=DEVICE, batch=8, e_max=E_MAX,
            kink_half=KINK_HALF, edge_half=2.0, y0=Y0,
            kink_centers=[Y0 - W_DOMAIN / 2.0, Y0 + W_DOMAIN / 2.0],
        )
        for key in ("E", "S", "Pkink", "Pedge"):
            data[f"{tag}_{key}"] = np.concatenate([r[key] for r in recs])
        data[f"{tag}_q"] = np.concatenate(
            [np.full(len(r["E"]), r["k"] - kc) for r in recs])
    np.savez(HERE / "layer_soc_exchange_best_data.npz", q=qs, **data)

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
        f"Top exchange {dz:.0f} meV + bottom SOC "
        rf"($\lambda_R$={lr} meV, $\lambda_{{SV}}$={lsv} meV): "
        "spin-coloured wall dispersion, 200 chains",
        fontsize=9.5,
    )
    fig.savefig(HERE / "layer_soc_exchange_best.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print("saved layer_soc_exchange_best.png")


if __name__ == "__main__":
    main()
